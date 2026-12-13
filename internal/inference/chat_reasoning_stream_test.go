package inference

import (
	"strings"
	"testing"

	"overgo/internal/gguf"
	"overgo/internal/modelapi"
	"overgo/internal/testcheck"
	"overgo/internal/tokenizer"
)

func TestChatReasoningStreamPromptState(t *testing.T) {
	const template = "<|channel>thought\n<channel|>"
	t.Run("native_control_token_delivery", func(t *testing.T) {
		runner := &Runner{preparedModel: preparedModel{
			file: &gguf.File{Metadata: []gguf.Metadata{gguf.StringMetadata("tokenizer.chat_template", template)}},
			vocab: &tokenizer.Vocab{Model: "llama", EOS: 6, EOT: tokenizer.NullToken, EOM: tokenizer.NullToken, Tokens: []tokenizer.Token{
				{Text: "<unrelated>", Type: tokenizer.TokenControl},
				{Text: "<|channel>", Type: tokenizer.TokenControl},
				{Text: "thought\n", Type: tokenizer.TokenNormal},
				{Text: "secret", Type: tokenizer.TokenNormal},
				{Text: "<channel|>", Type: tokenizer.TokenControl},
				{Text: "answer", Type: tokenizer.TokenNormal},
				{Text: "</s>", Type: tokenizer.TokenControl},
			}},
		}}
		stream := testcheck.Must(runner.NewChatOutputStreamForPrompt("assistant", nil, nil))(t)
		options := modelapi.GenerateOptions{OnToken: func(event modelapi.TokenEvent) error { _, err := stream.Accept(event.Piece); return err }}
		options.TokenEventDecoder = stream.(modelapi.ChatOutputTokenDecoder).TokenEventDecoder()
		var generated strings.Builder
		for index := range len(runner.vocab.Tokens) {
			event := modelapi.TokenEvent{ID: tokenizer.TokenID(index)}
			stopped := testcheck.Must(runner.deliverGenerationToken(&event, options, &generated))(t)
			if stopped != (index == len(runner.vocab.Tokens)-1) {
				t.Fatalf("stop changed at %d", index)
			}
		}
		message, err := stream.Finish()
		if err != nil || !message.ReasoningClosed || message.ReasoningContent != "secret" || message.Content != "answer" {
			t.Fatalf("native token delivery: %+v %v", message, err)
		}
	})
	t.Run("public_tool_stream_byte_boundaries", func(t *testing.T) {
		stream := testcheck.Must(modelapi.NewChatOutputStreamForPrompt("<think></think>", "assistant<think>\n", []modelapi.ChatTool{toolWeatherDefinition()}))(t)
		thought := `example <tool_call>{"name":"example","arguments":{}}</tool_call>`
		output := thought + `</think> Hello <tool_call>{"name":"weather","arguments":{"city":"東京"}}</tool_call>`
		var reasoning, content, arguments strings.Builder
		starts := 0
		for index := range len(output) {
			deltas := testcheck.Must(stream.Accept(output[index : index+1]))(t)
			for _, delta := range deltas {
				reasoning.WriteString(delta.ReasoningContent)
				content.WriteString(delta.Content)
				arguments.WriteString(delta.Arguments)
				if delta.Started {
					starts++
					if delta.Name != "weather" {
						t.Fatalf("wrong tool: %+v", delta)
					}
				}
			}
		}
		message := testcheck.Must(stream.Finish())(t)
		if !message.ReasoningClosed || starts != 1 || reasoning.String() != thought || content.String() != " Hello " || arguments.String() != `{"city":"東京"}` || message.ReasoningContent != reasoning.String() || message.Content != content.String() || len(message.ToolCalls) != 1 || message.ToolCalls[0].Function.Arguments != arguments.String() {
			t.Fatalf("stream/final mismatch: starts=%d reasoning=%q content=%q args=%q final=%+v", starts, reasoning.String(), content.String(), arguments.String(), message)
		}
	})
	t.Run("runner_prepared_tokens_and_tool_template", func(t *testing.T) {
		runner := &Runner{preparedModel: preparedModel{
			file: &gguf.File{Metadata: []gguf.Metadata{
				gguf.StringMetadata("tokenizer.chat_template", template),
				gguf.StringMetadata("tokenizer.chat_template.tool_use", "<think></think>"),
			}},
			vocab: &tokenizer.Vocab{Model: "llama", Tokens: []tokenizer.Token{
				{Text: "<|channel>thought", Type: tokenizer.TokenControl},
				{Text: "<think>", Type: tokenizer.TokenControl},
			}},
		}}
		stream := testcheck.Must(runner.NewChatOutputStreamForPrompt("original unprojected text", []tokenizer.TokenID{0}, nil))(t)
		deltas := testcheck.Must(stream.Accept("確認<channel|>answer"))(t)
		if len(deltas) != 1 || deltas[0].ReasoningContent != "確認" || deltas[0].Content != "answer" || deltas[0].Started {
			t.Fatalf("actual token state: %+v", deltas)
		}
		message, err := stream.Finish()
		if err != nil || message.ReasoningContent != "確認" || message.Content != "answer" {
			t.Fatalf("finish: %+v %v", message, err)
		}
		stream = testcheck.Must(runner.NewChatOutputStreamForPrompt("original text", []tokenizer.TokenID{1}, []modelapi.ChatTool{toolWeatherDefinition()}))(t)
		thought := `example <tool_call>{"name":"example","arguments":{}}</tool_call>`
		deltas = testcheck.Must(stream.Accept(thought))(t)
		for _, delta := range deltas {
			if delta.Started || delta.Name != "" || delta.Arguments != "" {
				t.Fatalf("thought emitted tool: %+v", delta)
			}
		}
		testcheck.Must(stream.Accept(`</think><tool_call>{"name":"weather","arguments":{"city":"Paris"}}</tool_call>`))(t)
		message, err = stream.Finish()
		if err != nil || message.ReasoningContent != thought || len(message.ToolCalls) != 1 || message.ToolCalls[0].Function.Name != "weather" {
			t.Fatalf("named template: %+v %v", message, err)
		}
		if _, err := runner.NewChatOutputStreamForPrompt("", []tokenizer.TokenID{tokenizer.TokenID(len(runner.vocab.Tokens))}, nil); err == nil {
			t.Fatal("invalid prepared token accepted")
		}
	})
}

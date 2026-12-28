package server

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"testing"

	"overgo/internal/modelapi"
	"overgo/internal/sampling"
	"overgo/internal/testcheck"
	"overgo/internal/tokenizer"
)

type declaredReasoningGenerator struct {
	*fakeGenerator
	template, prompt string
	preparedIDs      []tokenizer.TokenID
	afterToken       func()
	lastError        error
	controlPieces    map[tokenizer.TokenID]string
}

type decodedReasoningStream struct {
	modelapi.ChatOutputStream
	decoder modelapi.TokenEventDecoder
}

func (s decodedReasoningStream) TokenEventDecoder() modelapi.TokenEventDecoder { return s.decoder }

func (g *declaredReasoningGenerator) Generate(ctx context.Context, prompt string, options modelapi.GenerateOptions) ([]tokenizer.TokenID, string, error) {
	if g.afterToken != nil || options.TokenEventDecoder != nil {
		emit := options.OnToken
		options.OnToken = func(event modelapi.TokenEvent) error {
			if options.TokenEventDecoder != nil {
				var err error
				event.Piece, err = options.TokenEventDecoder(event.ID)
				if err != nil {
					return err
				}
			}
			if emit != nil {
				if err := emit(event); err != nil {
					return err
				}
			}
			if g.afterToken != nil {
				g.afterToken()
			}
			return nil
		}
	}
	ids, text, err := g.fakeGenerator.Generate(ctx, prompt, options)
	g.lastError = err
	return ids, text, err
}

func (g *declaredReasoningGenerator) FormatChat([]modelapi.ChatMessage) (string, error) {
	return g.prompt, nil
}
func (g *declaredReasoningGenerator) FormatChatWithOptions(messages []modelapi.ChatMessage, options modelapi.ChatFormatOptions) (string, error) {
	if _, err := g.fakeGenerator.FormatChatWithOptions(messages, options); err != nil {
		return "", err
	}
	return g.prompt, nil
}
func (g *declaredReasoningGenerator) NewChatOutputStreamForPrompt(prompt string, ids []tokenizer.TokenID, tools []modelapi.ChatTool) (modelapi.ChatOutputStream, error) {
	g.preparedIDs = slices.Clone(ids)
	stream, err := modelapi.NewChatOutputStreamForPrompt(g.template, prompt, tools)
	if err != nil {
		return nil, err
	}
	if g.controlPieces != nil {
		return decodedReasoningStream{ChatOutputStream: stream, decoder: func(id tokenizer.TokenID) (string, error) { return g.controlPieces[id], nil }}, nil
	}
	return stream, nil
}

func TestChatReasoningDeclaredChannels(t *testing.T) {
	t.Parallel()
	t.Run("muse-glimmer", checkRecipientRoutes)
	const gemma = "<|channel>thought\n<channel|>"
	t.Run("token_event_decoder_reaches_generation", func(t *testing.T) {
		for _, streaming := range []bool{false, true} {
			g := &declaredReasoningGenerator{fakeGenerator: &fakeGenerator{pieces: []string{"", "", "", ""}}, template: "<think></think>", prompt: "assistant", controlPieces: map[tokenizer.TokenID]string{30: "<think>", 31: "secret", 32: "</think>", 33: "answer"}}
			message, _, _ := runDeclaredReasoningRequest(t, newTestHandler(t, g), streaming, len(g.pieces)+1, "")
			if message.ReasoningContent != "secret" || message.Content != "answer" {
				t.Fatalf("token decoder not applied: %+v", message)
			}
		}
	})
	t.Run("progress_and_cancellation", func(t *testing.T) {
		for _, reasoning := range []bool{false, true} {
			for _, cancelEarly := range []bool{false, true} {
				g := &declaredReasoningGenerator{fakeGenerator: &fakeGenerator{pieces: []string{"first", " later"}}, template: gemma, prompt: "assistant"}
				field := `"content":"first"`
				if reasoning {
					g.prompt += "<|channel>thought\n"
					field = `"reasoning_content":"first"`
				}
				response := httptest.NewRecorder()
				ctx, cancel := context.WithCancelCause(t.Context())
				observed := false
				g.afterToken = func() {
					if observed {
						return
					}
					observed = true
					if !strings.Contains(response.Body.String(), field) {
						t.Errorf("output was withheld until completion: %s", response.Body.String())
					}
					if cancelEarly {
						cancel(context.Canceled)
					}
				}
				request := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(`{"messages":[{"role":"user","content":"question"}],"max_tokens":3,"stream":true}`)).WithContext(ctx)
				newTestHandler(t, g).ServeHTTP(response, request)
				cancel(nil)
				if !observed {
					t.Fatal("no progressive output")
				}
				if cancelEarly && (!errors.Is(g.lastError, context.Canceled) || strings.Contains(response.Body.String(), " later")) {
					t.Fatalf("cancellation: error=%v body=%s", g.lastError, response.Body.String())
				}
			}
		}
	})
	t.Run("legacy_provider_fallback", func(t *testing.T) {
		for _, streaming := range []bool{false, true} {
			message, _, _ := runDeclaredReasoningRequest(t, newTestHandler(t, &fakeGenerator{pieces: []string{"<think>literal</think>"}}), streaming, 2, "")
			if message.Content != "<think>literal</think>" || message.ReasoningContent != "" {
				t.Fatalf("provider fallback changed: %+v", message)
			}
		}
	})
	for _, test := range []struct{ name, template, prompt, output, reasoning, content, fields string }{
		{"declared", gemma, "assistant", "<|channel>thought\ncheck facts<channel|>answer", "check facts", "answer", ""},
		{"prompt_open", gemma, "assistant<|channel>thought\n", "check facts<channel|>answer", "check facts", "answer", ""},
		{"prompt_closed", "<think></think>", "assistant<think>\n\n</think>\n", "\nanswer", "", "\nanswer", ""},
		{"inkling", "<|content_thinking|><|content_text|>", "assistant", "<|content_thinking|>check<|content_text|>answer", "check", "answer", ""},
		{"plain", gemma, "assistant", "  answer 🙂\n", "", "  answer 🙂\n", ""},
		{"literal", gemma, "assistant", "guide: <|channel>thought\nquoted<channel|>text", "", "guide: <|channel>thought\nquoted<channel|>text", ""},
		{"undeclared", "", "assistant", "<think>literal</think>", "", "<think>literal</think>", ""},
		{"no_tools_literal", gemma, "assistant", "<tool_call>example</tool_call>", "", "<tool_call>example</tool_call>", ""},
		{"tool_choice_none", gemma, "assistant", "<|channel>thought\nr<channel|><tool_call>example</tool_call>", "r", "<tool_call>example</tool_call>", `,"tools":[{"type":"function","function":{"name":"weather","parameters":{"type":"object"}}}],"tool_choice":"none"`},
	} {
		t.Run(test.name, func(t *testing.T) {
			for split := range len(test.output) + 1 {
				for _, streaming := range []bool{false, true} {
					g := &declaredReasoningGenerator{fakeGenerator: &fakeGenerator{pieces: []string{test.output[:split], test.output[split:]}}, template: test.template, prompt: test.prompt}
					h := newTestHandler(t, g)
					message, _, _ := runDeclaredReasoningRequest(t, h, streaming, 3, test.fields)
					if message.ReasoningContent != test.reasoning || message.Content != test.content || len(message.ToolCalls) != 0 {
						t.Fatalf("split=%d stream=%v got=%+v want=%q / %q", split, streaming, message, test.reasoning, test.content)
					}
					if !slices.Equal(g.preparedIDs, g.fakeGenerator.promptIDs) || len(g.preparedIDs) == 0 {
						t.Fatal("parser did not receive actual prepared IDs")
					}
				}
			}
		})
	}
	t.Run("bytewise_unicode", func(t *testing.T) {
		output := "<think>🙂</think>π"
		var pieces []string
		for index := range len(output) {
			pieces = append(pieces, output[index:index+1])
		}
		g := &declaredReasoningGenerator{fakeGenerator: &fakeGenerator{pieces: pieces}, template: "<think></think>", prompt: "assistant"}
		h := testcheck.Must(New(Config{ModelID: testModelID, MaxTokens: len(pieces) + 1, DefaultTemperature: testNeutralTemperature, DefaultTopP: testFullTopP, Analysis: testAnalysisPolicy}, g))(t)
		message, _, _ := runDeclaredReasoningRequest(t, h, true, len(pieces)+1, "")
		if message.ReasoningContent != "🙂" || message.Content != "π" || len(message.ToolCalls) != 0 {
			t.Fatalf("message=%+v", message)
		}
	})
	t.Run("budgets_and_stops", func(t *testing.T) {
		for _, streaming := range []bool{false, true} {
			g := &declaredReasoningGenerator{fakeGenerator: &fakeGenerator{pieces: []string{"unfinished", " ignored"}}, template: gemma, prompt: "assistant<|channel>thought\n"}
			message, finish, usage := runDeclaredReasoningRequest(t, newTestHandler(t, g), streaming, 1, "")
			if message.ReasoningContent != "unfinished" || message.Content != "" || finish != "length" || usage.CompletionTokens != 1 {
				t.Fatalf("budget: %+v %s %+v", message, finish, usage)
			}
			g = &declaredReasoningGenerator{fakeGenerator: &fakeGenerator{pieces: []string{"checkHALT", "ignored"}}, template: gemma, prompt: "assistant<|channel>thought\n"}
			message, finish, usage = runDeclaredReasoningRequest(t, newTestHandler(t, g), streaming, 3, `,"stop":["HALT"]`)
			if message.ReasoningContent != "check" || message.Content != "" || finish != "stop" || usage.CompletionTokens != 1 {
				t.Fatalf("stop: %+v %s %+v", message, finish, usage)
			}
		}
	})
	t.Run("eager_constraint_content", func(t *testing.T) {
		for _, streaming := range []bool{false, true} {
			g := &declaredReasoningGenerator{fakeGenerator: &fakeGenerator{pieces: []string{`{"ok":true}`}}, template: "<think></think>", prompt: "assistant<think>\n"}
			message, _, _ := runDeclaredReasoningRequest(t, newTestHandler(t, g), streaming, 2, `,"response_format":{"type":"json_object"}`)
			if message.Content != `{"ok":true}` || message.ReasoningContent != "" {
				t.Fatalf("constrained answer hidden: %+v", message)
			}
		}
	})
	t.Run("reasoning_tool_example", func(t *testing.T) {
		thought := `example <tool_call>{"name":"example","arguments":{}}</tool_call>`
		call := `<tool_call>{"name":"weather","arguments":{"city":"Paris"}}</tool_call>`
		for _, streaming := range []bool{false, true} {
			g := &declaredReasoningGenerator{fakeGenerator: &fakeGenerator{pieces: []string{thought, "</think> Hello " + call}}, template: "<think></think>", prompt: "assistant<think>\n"}
			message, finish, _ := runDeclaredReasoningRequest(t, newTestHandler(t, g), streaming, 3, `,"tools":[{"type":"function","function":{"name":"weather","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}}]`)
			if message.ReasoningContent != thought || message.Content != " Hello " || finish != "tool_calls" || len(message.ToolCalls) != 1 || message.ToolCalls[0].Function.Name != "weather" || message.ToolCalls[0].Function.Arguments != `{"city":"Paris"}` || message.ToolCalls[0].ID == "" {
				t.Fatalf("tool separation: %+v finish=%s", message, finish)
			}
		}
	})
}

func runDeclaredReasoningRequest(t *testing.T, handler *Handler, streaming bool, maxTokens int, fields string) (modelapi.ChatMessage, string, completionUsage) {
	t.Helper()
	response := httptest.NewRecorder()
	body := fmt.Sprintf(`{"messages":[{"role":"user","content":"question"}],"max_tokens":%d,"stream":%v%s}`, maxTokens, streaming, fields)
	handler.ServeHTTP(response, httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(body)))
	requireStatus(t, response, http.StatusOK)
	if !streaming {
		var result chatResponse
		testcheck.NoError(t, json.Unmarshal(response.Body.Bytes(), &result))
		if len(result.Choices) != 1 {
			t.Fatalf("choices=%+v", result.Choices)
		}
		return result.Choices[0].Message, result.Choices[0].FinishReason, result.Usage
	}
	message := modelapi.ChatMessage{Role: modelapi.ChatRoleAssistant}
	var finish string
	var usage completionUsage
	for line := range strings.SplitSeq(response.Body.String(), "\n") {
		data, ok := strings.CutPrefix(line, "data: ")
		if !ok || data == "[DONE]" {
			continue
		}
		var wire map[string]json.RawMessage
		testcheck.NoError(t, json.Unmarshal([]byte(data), &wire))
		if wire["error"] != nil {
			t.Fatalf("stream error: %s", data)
		}
		var chunk chatStreamResponse
		testcheck.NoError(t, json.Unmarshal([]byte(data), &chunk))
		if chunk.Usage != nil {
			usage = *chunk.Usage
		}
		for _, choice := range chunk.Choices {
			message.Content += choice.Delta.Content
			message.ReasoningContent += choice.Delta.ReasoningContent
			if choice.FinishReason != nil {
				finish = *choice.FinishReason
			}
			for _, call := range choice.Delta.ToolCalls {
				if call.ID == "" && call.Function.Name == "" && call.Function.Arguments == "" {
					t.Fatalf("dummy tool delta: %s", data)
				}
				for len(message.ToolCalls) <= call.Index {
					message.ToolCalls = append(message.ToolCalls, modelapi.ChatToolCall{})
				}
				target := &message.ToolCalls[call.Index]
				if call.ID != "" {
					target.ID = call.ID
					target.Type = call.Type
					target.Function.Name = call.Function.Name
				}
				target.Function.Arguments += call.Function.Arguments
			}
		}
	}
	if finish == "" {
		t.Fatalf("missing terminal chunk: %s", response.Body.String())
	}
	return message, finish, usage
}

// TestChatStreamUsageCountsEachChoiceOnce checks the optional aggregate
// against the same request without streaming and the legacy terminal chunks.
func TestChatStreamUsageCountsEachChoiceOnce(t *testing.T) {
	t.Parallel()
	h := newTestHandler(t, &fakeGenerator{promptCached: 1})
	request := func(fields string) *httptest.ResponseRecorder {
		return serveTestRequest(h, http.MethodPost, "/v1/chat/completions",
			`{"messages":[{"role":"user","content":"hi"}],"max_tokens":2,"n":2`+fields+"}")
	}
	var whole chatResponse
	testcheck.NoError(t, json.Unmarshal(request("").Body.Bytes(), &whole))
	if len(whole.Choices) != 2 || whole.Usage.PromptTokens == 0 || whole.Usage.CompletionTokens != 4 ||
		whole.Usage.TotalTokens != whole.Usage.PromptTokens+4 || whole.Usage.PromptTokenDetails.CachedTokens != 1 {
		t.Fatalf("non-streamed response: %+v", whole)
	}
	for _, mode := range []string{"true", "false", ""} {
		fields := `,"stream":true`
		if mode != "" {
			fields += `,"stream_options":{"include_usage":` + mode + `}`
		}
		response := request(fields)
		if response.Code != http.StatusOK {
			t.Fatalf("include_usage=%q returned %d: %s", mode, response.Code, response.Body)
		}
		var finished, summaries int
		done := false
		for line := range strings.SplitSeq(response.Body.String(), "\n") {
			value, ok := strings.CutPrefix(line, "data: ")
			if !ok {
				continue
			}
			if done {
				t.Fatal("data after DONE")
			}
			if value == "[DONE]" {
				done = true
				continue
			}
			var chunk chatStreamResponse
			testcheck.NoError(t, json.Unmarshal([]byte(value), &chunk))
			if summaries != 0 || chunk.Choices == nil {
				t.Fatalf("unexpected chunk %s", value)
			}
			if len(chunk.Choices) == 0 {
				if mode != "true" || finished != 2 || chunk.Usage == nil || *chunk.Usage != whole.Usage {
					t.Fatalf("unexpected summary %s, want %+v", value, whole.Usage)
				}
				summaries++
				continue
			}
			terminal := chunk.Choices[0].FinishReason != nil
			if terminal {
				finished++
			}
			if (chunk.Usage != nil) != (mode == "" && terminal) {
				t.Fatalf("unexpected usage in %s", value)
			}
			if mode == "true" {
				var wire map[string]json.RawMessage
				testcheck.NoError(t, json.Unmarshal([]byte(value), &wire))
				if string(wire["usage"]) != "null" {
					t.Fatalf("missing null usage: %s", value)
				}
			}
		}
		if !done || finished != 2 || (summaries == 1) != (mode == "true") {
			t.Fatalf("incomplete stream: %s", response.Body)
		}
	}
	for _, fields := range []string{
		`,"stream_options":{"include_usage":true}`,
		`,"stream":true,"stream_options":{"include_usage":"yes"}`,
		`,"stream":true,"stream_options":{"unknown":true}`,
	} {
		if got := request(fields); got.Code != http.StatusBadRequest {
			t.Errorf("accepted %s: %d", fields, got.Code)
		}
	}
}

func TestChatSchemaAfterThinking(t *testing.T) {
	t.Parallel()
	const schema = `,"response_format":{"type":"json_schema","json_schema":{"name":"answer","schema":{"type":"object","properties":{"ok":{"const":true}},"required":["ok"],"additionalProperties":false}}}`
	const result = `{"ok":true}`
	for _, row := range []struct {
		name, prompt string
		thought      bool
		pieces       []string
		budget       int
		want, note   string
	}{
		{"prefilled", "assistant<think>\n", true, []string{"1 < 2", "</thi", "nk>\n", result}, 5, result, "1 < 2"},
		{"generated", "assistant", true, []string{"<think>", "check", "</think>", result}, 5, result, "check"},
		{"cut short", "assistant<think>\n", true, []string{"check", "</think>", result}, 1, "", "check"},
		{"disabled", "assistant<think>\n</think>\n", false, []string{result}, 2, result, ""},
	} {
		for _, streaming := range []bool{false, true} {
			g := &declaredReasoningGenerator{fakeGenerator: &fakeGenerator{pieces: row.pieces}, template: "<think></think>", prompt: row.prompt}
			message, finish, _ := runDeclaredReasoningRequest(t, newTestHandler(t, g), streaming, row.budget, schema+fmt.Sprintf(`,"chat_template_kwargs":{"enable_thinking":%t}`, row.thought))
			if message.Content != row.want || message.ReasoningContent != row.note || row.want == "" && finish != "length" {
				t.Errorf("%s stream=%t: content %q, reasoning %q, finish %s", row.name, streaming, message.Content, message.ReasoningContent, finish)
			}
			// The fake generator emits the pieces it was given. Replay them
			// through the grammar actually selected for this request.
			if streaming || row.want == "" {
				continue
			}
			var pieces [][]byte
			for _, piece := range row.pieces {
				pieces = append(pieces, []byte(piece))
			}
			answer := len(pieces) - 1
			pieces = append(pieces, []byte(`{"ok":false}`), nil)
			vocab := testcheck.Must(sampling.NewGBNFVocabulary(pieces, []int{answer + 2}, nil))(t)
			grammar := testcheck.Must(vocab.Compile(g.gbnfSource, g.gbnfRoot, sampling.GBNFLazyOptions{}))(t)
			sampler := testcheck.Must(sampling.New(sampling.Config{GBNF: grammar}))(t)
			for token := range answer {
				testcheck.NoError(t, sampler.AcceptToken(token))
			}
			if sampler.AcceptToken(answer+1) == nil {
				t.Fatalf("%s accepted the wrong value after the reasoning", row.name)
			}
			testcheck.NoError(t, sampler.AcceptToken(answer))
			testcheck.NoError(t, sampler.AcceptToken(answer+2))

		}
	}
}

// Split recipient headers and ATEM across token boundaries. Both wire
// formats must keep the thought separate from visible text and calls.
func checkRecipientRoutes(t *testing.T) {
	const template = "<|start|>assistant to=self<|message|><|eom|><atem:function_calls>"
	const settings = `,"temperature":1,"top_p":0.95,"top_k":64,"seed":42`
	const tool = `"name":"lookup_gate","parameters":{"type":"object","properties":{"flight":{"type":"string"}}}`
	const args = `{"flight":"AP42"}`
	for _, call := range []bool{false, true} {
		for _, stream := range []bool{false, true} {
			pieces := []string{" to=self<|mess", "age|>checking<|eom|><|start|>assistant to="}
			chatFields := settings + `,"chat_template_kwargs":{"reasoning_effort":"high"}`
			responseFields := settings + `,"reasoning":{"effort":"high","summary":"auto"}`
			if call {
				chatFields += `,"tools":[{"type":"function","function":{` + tool + `}}]`
				responseFields = settings + `,"reasoning":{"effort":"high"},"tools":[{"type":"function",` + tool + `}]`
				pieces = append(pieces, `lookup_gate<|message|><atem:function_calls><atem:invoke name="lookup_gate"><atem:parameter name="flight">AP`, `42</atem:parameter></atem:invoke></atem:function_calls><|eot|>`)
			} else {
				pieces = append(pieces, "user<|message|>B", "9<|eot|>")
			}
			generator := func() *declaredReasoningGenerator {
				return &declaredReasoningGenerator{fakeGenerator: &fakeGenerator{pieces: pieces}, template: template, prompt: "<|start|>assistant"}
			}
			check := func(g *declaredReasoningGenerator) {
				if g.sampling.Temperature != 1 || g.sampling.TopP != 0.95 || g.sampling.TopK != 64 || g.sampling.Seed != 42 || g.chatOptions.TemplateKwargs["reasoning_effort"] != "high" {
					t.Fatalf("lost sampling or effort: %+v %+v", g.sampling, g.chatOptions.TemplateKwargs)
				}
			}
			g := generator()
			msg, finish, _ := runDeclaredReasoningRequest(t, newTestHandler(t, g), stream, len(pieces)+1, chatFields)
			check(g)
			if msg.ReasoningContent != "checking" || call && (finish != "tool_calls" || msg.Content != "" || len(msg.ToolCalls) != 1 || msg.ToolCalls[0].Function.Name != "lookup_gate" || msg.ToolCalls[0].Function.Arguments != args) ||
				!call && (finish != "stop" || msg.Content != "B9" || len(msg.ToolCalls) != 0) {
				t.Fatalf("chat stream=%t call=%t: %s %+v", stream, call, finish, msg)
			}
			g = generator()
			body := fmt.Sprintf(`{"input":"question","max_output_tokens":%d,"store":false,"stream":%t%s}`, len(pieces)+1, stream, responseFields)
			res := serveTestRequest(newTestHandler(t, g), http.MethodPost, "/v1/responses", body)
			requireStatus(t, res, http.StatusOK)
			check(g)
			var result responsesResponse
			if stream {
				for line := range strings.SplitSeq(res.Body.String(), "\n") {
					if data, ok := strings.CutPrefix(line, "data: "); ok && data != "[DONE]" {
						var event struct {
							Type     string
							Response responsesResponse
						}
						testcheck.NoError(t, json.Unmarshal([]byte(data), &event))
						if event.Type == "response.completed" {
							result = event.Response
						}
					}
				}
			} else {
				testcheck.NoError(t, json.Unmarshal(res.Body.Bytes(), &result))
			}
			if result.Status != "completed" || call && len(result.Output) != 1 ||
				!call && (len(result.Output) != 2 || result.Output[0].Type != "reasoning" || len(result.Output[0].Summary) != 1 || result.Output[0].Summary[0].Text != "checking") {
				t.Fatalf("response stream=%t call=%t: %s", stream, call, res.Body)
			}
			item := result.Output[len(result.Output)-1]
			if call && (item.Type != "function_call" || item.Name != "lookup_gate" || item.Arguments != args || item.CallID == "") ||
				!call && (item.Type != "message" || len(item.Content) != 1 || item.Content[0].Text != "B9") {
				t.Fatalf("response stream=%t call=%t: %+v", stream, call, item)
			}
		}
	}
}

func TestToolGrammarFollowsReasoningOnChatAndResponses(t *testing.T) {
	t.Parallel()
	const open = "<|channel>thought"
	const close = "<channel|>"
	for _, route := range []struct{ path, body, off string }{
		{"/v1/chat/completions", `{"max_tokens":2,"messages":[{"role":"user","content":"weather?"}],"tools":[{"type":"function","function":{"name":"weather","parameters":{"type":"object"}}}]`, `,"chat_template_kwargs":{"enable_thinking":false}`},
		{"/v1/responses", `{"max_output_tokens":2,"input":"weather?","store":false,"tools":[{"type":"function","name":"weather","parameters":{"type":"object"}}]`, `,"reasoning":{"effort":"none"}`},
	} {
		for _, tc := range []struct {
			prompt, option string
			guarded        bool
		}{
			{"assistant" + open, "", true}, {"assistant", "", true}, {"assistant" + close, "", false}, {"assistant", route.off, false},
		} {
			g := &declaredReasoningGenerator{fakeGenerator: &fakeGenerator{pieces: []string{"ok"}}, template: open + close + "<tool_call>", prompt: tc.prompt}
			h := newTestHandler(t, g)
			res := serveTestRequest(h, http.MethodPost, route.path, route.body+tc.option+"}")
			requireStatus(t, res, http.StatusOK)
			if len(g.gbnfPatterns) != 1 || strings.Contains(g.gbnfPatterns[0], `<channel\|>`) != tc.guarded || !strings.Contains(g.gbnfPatterns[0], "<tool_call>") {
				t.Fatalf("%s %q %s: trigger %q", route.path, tc.prompt, tc.option, g.gbnfPatterns)
			}
		}
	}
}

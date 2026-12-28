package server

import (
	"errors"
	"net/http"
	"strings"
	"testing"

	"overgo/internal/modelapi"
)

type testToolOutputStream struct {
	deltas []modelapi.ChatToolCallDelta
}

func (s *testToolOutputStream) Accept(string) ([]modelapi.ChatToolCallDelta, error) {
	return s.deltas, nil
}

func (*testToolOutputStream) Finish() (modelapi.ChatMessage, error) {
	return modelapi.ChatMessage{}, errors.New("unused")
}

func TestBoundedProtocolTokens(t *testing.T) {
	t.Parallel()
	defaultTokens := testRuntimePolicy().Serving.OutputTokens
	value := 4
	invalid := 33
	for _, test := range []struct {
		name       string
		configured *int
		required   bool
		want       int
		wantError  string
	}{
		{name: "default", want: defaultTokens},
		{name: "required", required: true, wantError: "max_tokens is required"},
		{name: "configured", configured: &value, want: 4},
		{name: "bounded", configured: &invalid, wantError: "must be in [0,32]"},
	} {
		t.Run(test.name, func(t *testing.T) {
			got, err := boundedProtocolTokens(
				test.configured, defaultTokens, 32, "max_tokens", test.required,
			)
			if test.wantError != "" {
				if err == nil || !strings.Contains(err.Error(), test.wantError) {
					t.Fatalf("error = %v", err)
				}
				return
			}
			if err != nil || got != test.want {
				t.Fatalf("tokens = %d, error = %v", got, err)
			}
		})
	}
}

func TestToolDeltaStreamRejectsNegativeIndex(t *testing.T) {
	t.Parallel()
	stream := &toolDeltaStream{output: &testToolOutputStream{deltas: []modelapi.ChatToolCallDelta{{
		Index: -1, Started: true,
	}}}}
	if _, err := stream.accept("bad"); err == nil {
		t.Fatal("negative tool-stream index accepted")
	}
}

func TestAToolCallCutAtTheOutputLimitSaysSo(t *testing.T) {
	t.Parallel()
	const partial = `before<tool_call><function=weather><parameter=city>Par`
	for _, tc := range []struct{ path, body, reason string }{
		{"/v1/chat/completions", `{"messages":[{"role":"user","content":"weather?"}],"tools":[{"type":"function","function":{"name":"weather","parameters":{"type":"object"}}}],"max_tokens":1`, `"finish_reason":"length"`},
		{"/v1/responses", `{"input":"weather?","store":false,"tools":[{"type":"function","name":"weather","parameters":{"type":"object"}}],"max_output_tokens":1`, `"status":"incomplete"`},
		{"/v1/messages", `{"messages":[{"role":"user","content":"weather?"}],"tools":[{"name":"weather","input_schema":{"type":"object"}}],"max_tokens":1`, `"stop_reason":"max_tokens"`},
	} {
		for _, mode := range []string{"}", `,"stream":true}`} {
			h := newTestHandler(t, &fakeGenerator{pieces: []string{partial}})
			h.host.parseChatOutput = func(text string, tools []modelapi.ChatTool) (modelapi.ChatMessage, error) {
				return modelapi.ParseChatOutput("<function=example_function_name>", text, tools)
			}
			res := serveTestRequest(h, http.MethodPost, tc.path, tc.body+mode)
			text := res.Body.String()
			for _, events := range [][2]string{{"content_block_start", "content_block_stop"}, {"response.output_item.added", "response.output_item.done"}} {
				if strings.Count(text, "event: "+events[0]) != strings.Count(text, "event: "+events[1]) {
					t.Errorf("unclosed %s: %s", events[0], text)
				}
			}
			if res.Code != http.StatusOK || !strings.Contains(text, "before") || !strings.Contains(text, tc.reason) || strings.Contains(text, "generation_error") || strings.Contains(text, "unterminated block") {
				t.Errorf("%s %s status=%d body=%s", tc.path, mode, res.Code, text)
			}
		}
	}
}

func TestToolParseFailureNeedsAnActualCutoff(t *testing.T) {
	t.Parallel()
	for _, tc := range []struct{ output, limit string }{
		{"<tool_call>broken</tool_call>", "1"},
		{"<tool_call>unfinished", "2"},
	} {
		h := newTestHandler(t, &fakeGenerator{pieces: []string{tc.output}})
		h.host.parseChatOutput = func(text string, tools []modelapi.ChatTool) (modelapi.ChatMessage, error) {
			return modelapi.ParseChatOutput("<function=example_function_name>", text, tools)
		}
		res := serveTestRequest(h, http.MethodPost, "/v1/chat/completions", `{"messages":[{"role":"user","content":"weather?"}],"tools":[{"type":"function","function":{"name":"weather","parameters":{"type":"object"}}}],"max_tokens":`+tc.limit+"}")
		if res.Code != http.StatusInternalServerError {
			t.Fatalf("malformed generation %q: %d %s", tc.output, res.Code, res.Body.String())
		}
	}
}

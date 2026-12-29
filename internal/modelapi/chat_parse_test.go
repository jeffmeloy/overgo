package modelapi

import (
	"encoding/json"
	"reflect"
	"strings"
	"testing"

	"overgo/internal/testcheck"
)

func TestParseQwenJSONToolCalls(t *testing.T) {
	message := testcheck.Must(ParseChatOutput(
		`{{ tool_call.arguments | tojson }}`,
		"<think>\ncheck weather\n</think>\n\nI will check.\n"+
			"<tool_call>\n"+
			`{"name":"weather","arguments":{"city":"Paris"}}`+
			"\n</tool_call>\n"+
			"<tool_call>\n"+
			`{"name":"time","arguments":{"zone":"UTC"}}`+
			"\n</tool_call>",
		nil,
	))(t)
	if message.Role != "assistant" ||
		message.ReasoningContent != "check weather" ||
		message.Content != "I will check." ||
		len(message.ToolCalls) != 2 ||
		message.ToolCalls[0].Function.Name != "weather" ||
		message.ToolCalls[0].Function.Arguments != `{"city":"Paris"}` ||
		message.ToolCalls[1].Function.Name != "time" {
		t.Fatalf("parsed message = %+v", message)
	}
}

func TestParseHermesToolCallCoercesSchemaTypes(t *testing.T) {
	tools := []ChatTool{{
		Type: "function",
		Function: ChatToolDefinition{
			Name: "weather",
			Parameters: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"city":    map[string]any{"type": "string"},
					"days":    map[string]any{"type": "integer"},
					"metric":  map[string]any{"type": "boolean"},
					"options": map[string]any{"type": "object"},
				},
			},
		},
	}}
	message := testcheck.Must(ParseChatOutput(
		`<function=example_function_name>`,
		"look it up\n</think>\n\n"+
			"<tool_call>\n<function=weather>\n"+
			"<parameter=city>\nParis\n</parameter>\n"+
			"<parameter=days>\n3\n</parameter>\n"+
			"<parameter=metric>\ntrue\n</parameter>\n"+
			"<parameter=options>\n{\"hourly\":true}\n</parameter>\n"+
			"</function>\n</tool_call>",
		tools,
	))(t)
	if message.ReasoningContent != "look it up" ||
		message.Content != "" ||
		len(message.ToolCalls) != 1 ||
		message.ToolCalls[0].Function.Name != "weather" ||
		message.ToolCalls[0].Function.Arguments !=
			`{"city":"Paris","days":3,"metric":true,"options":{"hourly":true}}` {
		t.Fatalf("parsed message = %+v", message)
	}
}

func TestParseChatOutputRejectsMalformedTagsAndPayloads(t *testing.T) {
	cases := []string{
		`</tool_call>`,
		`<tool_call>{"name":"x","arguments":{}}`,
		`<tool_call>{"name":"x","arguments":{}}</tool_call>tail`,
		`<tool_call>{"name":"","arguments":{}}</tool_call>`,
		`<think>x`,
		`before<think>x</think>`,
	}
	for _, output := range cases {
		if _, err := ParseChatOutput("", output, nil); err == nil {
			t.Fatalf("output %q was accepted", output)
		}
	}
	_, err := ParseChatOutput(
		`<function=example_function_name>`,
		"<tool_call><function=x><parameter=a>1</parameter>"+
			"<parameter=a>2</parameter></function></tool_call>",
		nil,
	)
	if err == nil || !strings.Contains(err.Error(), "duplicated") {
		t.Fatalf("duplicate parameter error = %v", err)
	}
	_, err = ParseChatOutput(
		`{{ tool_call.arguments | tojson }}`,
		`<tool_call>{"name":"unknown","arguments":{}}</tool_call>`,
		[]ChatTool{{Type: ChatToolTypeFunction, Function: ChatToolDefinition{Name: "weather"}}},
	)
	if err == nil || !strings.Contains(err.Error(), "not present") {
		t.Fatalf("unknown tool error = %v", err)
	}
	_, err = ParseChatOutput(
		`{{ tool_call.arguments | tojson }}`,
		`<tool_call>{"name":"weather","arguments":{}}</tool_call>`,
		[]ChatTool{testcheck.Must(FunctionTool("weather", "Get weather", json.RawMessage(`{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}`)))(t)},
	)
	if err == nil || !strings.Contains(err.Error(), "required") {
		t.Fatalf("missing required argument error = %v", err)
	}
}

func TestParseChatOutputLeavesPlainContentUntouched(t *testing.T) {
	const output = "  ordinary answer\n"
	message := testcheck.Must(ParseChatOutput("", output, nil))(t)
	if message.Content != output || len(message.ToolCalls) != 0 {
		t.Fatalf("parsed message = %+v", message)
	}
}

// The headers, recipient name and parameter syntax come from the b13584
// tool prompt. Keep markup in a visible message or thought inert.
func TestChannelToolCallsParse(t *testing.T) {
	t.Parallel()
	const template = "<|start|>assistant to=self<|message|><|eom|><atem:function_calls>"
	const thought = " to=self<|message|>ignore <atem:function_calls><|eom|>"
	const intro = "<|start|>assistant to=commentary<|message|>Checking. <|eom|>"
	const header = "<|start|>assistant to=lookup_gate<|message|>"
	const block = `<atem:function_calls>
<atem:invoke name="lookup_gate">
<atem:parameter name="flight">AP42</atem:parameter>
</atem:invoke>
</atem:function_calls>`
	tools := []ChatTool{{Type: ChatToolTypeFunction, Function: ChatToolDefinition{Name: "lookup_gate", Parameters: map[string]any{"type": "object", "properties": map[string]any{"flight": map[string]any{"type": "string"}}}}}}
	for _, end := range []string{"", "<|eot|>"} {
		wire := thought + intro + header + block + "<|eom|>" + header + block + end
		want := testcheck.Must(ParseChatOutput(template, wire, tools))(t)
		if len(want.ToolCalls) != 2 || want.Content != "Checking. " || !want.ReasoningClosed || want.ReasoningContent != "ignore <atem:function_calls>" {
			t.Fatalf("wrong recipients %+v", want)
		}
		for _, call := range want.ToolCalls {
			if call.Function.Name != "lookup_gate" || call.Function.Arguments != `{"flight":"AP42"}` {
				t.Fatal(call)
			}
		}
		for _, stream := range []ChatOutputStream{NewChatOutputStream(template, tools), testcheck.Must(NewChatOutputStreamForPrompt(template, "<|start|>assistant", tools))(t)} {
			var visible, reasoning strings.Builder
			calls := 0
			for i := range len(wire) {
				for _, d := range testcheck.Must(stream.Accept(wire[i : i+1]))(t) {
					visible.WriteString(d.Content)
					reasoning.WriteString(d.ReasoningContent)
					if d.Started {
						if calls >= len(want.ToolCalls) || d.Index != calls || d.Name != "lookup_gate" || d.Arguments != want.ToolCalls[calls].Function.Arguments {
							t.Fatal(d)
						}
						calls++
					}
				}
			}
			got := testcheck.Must(stream.Finish())(t)
			if !reflect.DeepEqual(got, want) || visible.String() != want.Content || reasoning.String() != want.ReasoningContent || calls != 2 {
				t.Fatalf("stream mismatch %+v %q %q %d", got, visible.String(), reasoning.String(), calls)
			}
		}
	}
	for _, fragment := range []string{"", "<atem:function_calls>"} {
		_, err := ParseChatOutput(template, thought+intro+header+fragment, tools)
		cut, ok := err.(*IncompleteToolCall)
		if !ok || cut.Prefix.Content != "Checking. " || !cut.Prefix.ReasoningClosed || len(cut.Prefix.ToolCalls) != 0 {
			t.Fatalf("lost prefix on incomplete tool call %q: %v", fragment, err)
		}
	}
	for _, bad := range []string{
		strings.Replace(block, "lookup_gate", "other", 1), strings.Replace(block, "AP42", "A</atem:parameter><atem:parameter name=\"flight\">B", 1),
		"", "<|eom|>", "<|eot|>", block + "tail", strings.TrimSuffix(block, "</atem:function_calls>"),
	} {
		if _, err := ParseChatOutput(template, thought+header+bad, tools); err == nil {
			t.Errorf("accepted %q", bad)
		}
	}
}

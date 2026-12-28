package modelapi

import (
	"reflect"
	"strings"
	"testing"

	"overgo/internal/testcheck"
)

// The headers, recipient name and parameter syntax come from the b13584
// tool prompt. Keep markup in a visible message or thought inert.
func TestChannelToolCallsParse(t *testing.T) {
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

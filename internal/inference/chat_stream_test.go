package inference

import (
	"strings"
	"testing"

	"overgo/internal/testcheck"
)

func TestJSONChatOutputStreamDeltas(t *testing.T) {
	stream := NewChatOutputStream(
		`{{ tool_call.arguments | tojson }}`,
		nil,
	)
	pieces := []string{
		`<tool_call>{"name":"weather","arguments":`,
		`{"city":"Pa`,
		`ris"}}</tool_call>`,
	}
	want := []ChatToolCallDelta{
		{Index: 0, Name: "weather", Started: true},
		{Index: 0, Name: "weather", Arguments: `{"city":"Pa`},
		{Index: 0, Name: "weather", Arguments: `ris"}`},
	}
	assertChatStreamDeltas(t, stream, pieces, want)
}

func TestHermesChatOutputStreamDeltas(t *testing.T) {
	tools := []ChatTool{{
		Type: "function",
		Function: ChatToolDefinition{
			Name: "weather",
			Parameters: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"city": map[string]any{"type": "string"},
				},
			},
		},
	}}
	stream := NewChatOutputStream(
		`<function=example_function_name>`,
		tools,
	)
	pieces := []string{
		"<tool_call><function=weather><parameter=city>\n",
		`Pa`,
		"ris\n</parameter></function></tool_call>",
	}
	want := []ChatToolCallDelta{
		{Index: 0, Name: "weather", Arguments: `{"city":"`, Started: true},
		{Index: 0, Name: "weather", Arguments: `Pa`},
		{Index: 0, Name: "weather", Arguments: `ris"}`},
	}
	assertChatStreamDeltas(t, stream, pieces, want)
}

func assertChatStreamDeltas(
	t *testing.T,
	stream ChatOutputStream,
	pieces []string,
	want []ChatToolCallDelta,
) {
	t.Helper()
	var got []ChatToolCallDelta
	for _, piece := range pieces {
		deltas := testcheck.Must(stream.Accept(piece))(t)
		got = append(got, deltas...)
	}
	if len(got) != len(want) {
		t.Fatalf("delta count = %d, want %d: %#v", len(got), len(want), got)
	}
	for index := range want {
		if got[index] != want[index] {
			t.Fatalf("delta %d = %#v, want %#v", index, got[index], want[index])
		}
	}
	message := testcheck.Must(stream.Finish())(t)
	if len(message.ToolCalls) != 1 || message.ToolCalls[0].Function.Name != "weather" {
		t.Fatalf("message = %#v", message)
	}
}

// TestHermesArgumentsSurviveEveryChunkBoundary streams Hermes weather calls one byte at a time, so every boundary falls
// somewhere, inside </parameter> and </function> among them (SQA-778): the argument text streamed so far is always a
// prefix of what the whole output parses to, and all of it is that. Paris followed by a piece ending in the closing
// tag's opening angle bracket once streamed the bracket, which the next piece took back as an error; a literal
// less-than in a value and a character split across pieces stand as text.
func TestHermesArgumentsSurviveEveryChunkBoundary(t *testing.T) {
	tools := []ChatTool{{
		Type: "function",
		Function: ChatToolDefinition{
			Name: "weather",
			Parameters: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"city": map[string]any{"type": "string"},
					"days": map[string]any{"type": "integer"},
				},
			},
		},
	}}
	const template = `<function=example_function_name>`
	for _, city := range []string{"Paris", "Paris<France", "São Paulo"} {
		output := "<tool_call>\n<function=weather>\n<parameter=city>\n" + city +
			"\n</parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>"
		whole := testcheck.Must(parseChatOutput(template, output, tools))(t)
		if len(whole.ToolCalls) != 1 {
			t.Fatalf("the whole %q call parses to %#v, want one tool call", city, whole)
		}
		want := whole.ToolCalls[0].Function.Arguments
		stream := NewChatOutputStream(template, tools)
		var streamed strings.Builder
		for index := range len(output) {
			deltas, err := stream.Accept(output[index : index+1])
			if err != nil {
				t.Fatalf("the %q call split after byte %d (%q): %v", city, index, output[:index+1], err)
			}
			for _, delta := range deltas {
				streamed.WriteString(delta.Arguments)
			}
			if !strings.HasPrefix(want, streamed.String()) {
				t.Fatalf("the %q call split after byte %d (%q) streamed arguments %q, which the whole call's %q does not begin with", city, index, output[:index+1], streamed.String(), want)
			}
		}
		finished := testcheck.Must(stream.Finish())(t)
		if streamed.String() != want || len(finished.ToolCalls) != 1 || finished.ToolCalls[0].Function.Arguments != want {
			t.Fatalf("the %q call streamed arguments %q and finished as %#v, want %q both", city, streamed.String(), finished, want)
		}
	}
}

// TestJSONToolSnapshotReadsMalformedOutputAsNoCall holds a model's tool payload whose name or key is no JSON string, or
// no valid JSON, to what it is: the model's own text, which names no call and fails nothing (jsonText).
func TestJSONToolSnapshotReadsMalformedOutputAsNoCall(t *testing.T) {
	for _, payload := range []string{`{"name":5,"arguments":{}}`, `{"name":"a\qb","arguments":{}}`, `{5:1,"name":"x"}`} {
		snapshot, err := jsonToolSnapshot(payload)
		if err != nil || snapshot.name != "" {
			t.Errorf("%s: snapshot %+v, error %v; want no call and no error", payload, snapshot, err)
		}
	}
	snapshot := testcheck.Must(jsonToolSnapshot(`{"name":"weather","arguments":{"city":"Paris"}}`))(t)
	if snapshot.name != "weather" || snapshot.arguments != `{"city":"Paris"}` {
		t.Fatalf("well-formed call read as %+v", snapshot)
	}
}

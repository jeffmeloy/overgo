package modelapi

import (
	"encoding/json"
	"testing"

	"overgo/internal/testcheck"
)

// OpenAI clients mark every tool strict; the tool still decodes, keeping the rest of its definition.
func TestChatToolAcceptsStrict(t *testing.T) {
	var tool ChatTool
	data := `{"type":"function","function":{"name":"read","description":"Read a file",` +
		`"parameters":{"type":"object","properties":{}},"strict":false}}`
	testcheck.NoError(t, json.Unmarshal([]byte(data), &tool))
	if tool.Function.Name != "read" || tool.Function.Strict == nil || *tool.Function.Strict {
		t.Fatalf("tool = %+v", tool.Function)
	}
}

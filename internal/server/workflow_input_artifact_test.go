package server

import (
	"encoding/json"
	"strings"
	"testing"

	"overgo/internal/testcheck"
)

// TestWorkflowInputArtifactControl pins the artifact control's validation:
// the page fills it from a media card's stored id, and a value that is no
// artifact id is refused before any run, while a well-formed id passes.
func TestWorkflowInputArtifactControl(t *testing.T) {
	t.Parallel()
	if !validControlType(workflowControlArtifact) {
		t.Fatal("the artifact control type is not a valid capability control")
	}
	controls := []workflowControl{{Name: "source_artifact", Type: workflowControlArtifact}, {Name: "seed", Type: workflowControlInteger}}
	valid := json.RawMessage(`{"source_artifact": "file:sha256:` + strings.Repeat("ab", 32) + `", "seed": 7}`)
	testcheck.Must(validateWorkflowInput(controls, valid))(t)
	for name, raw := range map[string]json.RawMessage{
		"not an id":    json.RawMessage(`{"source_artifact": "clip.gif"}`),
		"not a string": json.RawMessage(`{"source_artifact": 7}`),
	} {
		if _, err := validateWorkflowInput(controls, raw); err == nil {
			t.Errorf("%s: admitted %s", name, raw)
		}
	}
}

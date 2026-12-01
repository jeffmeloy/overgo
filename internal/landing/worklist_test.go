package landing

import (
	"encoding/json"
	"slices"
	"testing"

	"overgo/internal/testcheck"
)

// TestRefusalsAreListedByTheRuleThatRefusedThem holds the worklist to the refusals the record keeps: two attempts
// refused by the style rule, one of whose refusals said its edit, are listed as the rule with 2 (1 with an edit), ahead
// of a test that failed once, and the refusal the record kept no cause for, as it kept none before
// session-leftovers/ended-session, is not listed.
func TestRefusalsAreListedByTheRuleThatRefusedThem(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	for _, refused := range []string{
		"gate: land: invariants: failed tests/packages: overgo/internal/p: TestPHolds, overgo/internal/p",
		"gate: land: rules: new Go style findings: internal/p/p.go:1: missing doc comment",
		"gate: land: rules: new Go style findings: internal/p/q.go:2: error text begins with capital letter; edit: start with a small letter",
	} {
		testcheck.Must(RecordRefusal(root, Classify("row/do", refused)))(t)
	}
	testcheck.Must(RecordRefusal(root, Refusal{Reference: "row/do", Class: "lanes"}))(t)
	listed := testcheck.Must(Worklist(root))(t)
	got := make([][3]any, 0, len(listed))
	for _, item := range listed {
		got = append(got, [3]any{item.By, item.Refusals, item.Edits})
	}
	want := [][3]any{{"style", 2, 1}, {"overgo/internal/p: TestPHolds", 1, 0}}
	if !slices.Equal(got, want) {
		t.Fatalf("the worklist is %v, want %v", got, want)
	}
	modelCaused := func(refusal string) bool {
		raw := testcheck.Must(json.Marshal(Classify("row/do", refusal)))(t)
		var decoded struct {
			ModelCaused bool `json:"model_caused"`
		}
		testcheck.NoError(t, json.Unmarshal(raw, &decoded))
		return decoded.ModelCaused
	}
	if !modelCaused("gate: land: scorecard: Carbon-500M regressed") {
		t.Error("scorecard refusal was not marked model_caused")
	}
	if !modelCaused("gate: land: lanes: lane device: TestCUDA failed") {
		t.Error("device lane refusal was not marked model_caused")
	}
	if modelCaused("gate: land: lanes: lane webui: TestWebUIBrowserLayout failed") {
		t.Error("webui lane refusal was marked model_caused")
	}
	if modelCaused("gate: land: rules: new Go style findings: internal/p/p.go:1: missing doc comment") {
		t.Error("rules refusal was marked model_caused")
	}
}

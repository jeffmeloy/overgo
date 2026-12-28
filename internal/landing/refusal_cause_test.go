package landing

import (
	"encoding/json"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"overgo/internal/processlock"
	"overgo/internal/testcheck"
	"overgo/internal/testevidence"
)

// TestARefusalKeepsItsCause holds the refusal record to the cause each plan review counts refusals by
// (refusal-causes/refusal-cause, SQA-642): a refusal no stage made, one of a stage and one of the rules stage are each
// kept with the full first line of their text past the gate's prefix, without cutting long causes, and with their class
// and rules as before.
func TestARefusalKeepsItsCause(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	long := "land: " + strings.Repeat("a cause that runs on ", 40)
	for _, text := range []string{
		"land: the change removes row/old from the plan without landing it: retire it with go run ./cmd/plan -retire",
		"gate: land: verify: land: no check of row/do fails on an assertion\nthe rest of the output",
		"gate: land: rules: new sort.Slice (use slices.SortFunc) in internal/p/p.go",
		long,
	} {
		testcheck.Must(RecordRefusal(t.Context(), trunkAt(t, root), Classify("row/do", text)))(t)
	}
	data := testcheck.Must(os.ReadFile(filepath.Join(root, processlock.StateDirectory, processlock.LandingRefusals.Name())))(t)
	var kept []struct {
		Class string   `json:"class"`
		Rules []string `json:"rules"`
		Cause string   `json:"cause"`
	}
	testcheck.NoError(t, json.Unmarshal(data, &kept))
	if len(kept) != 4 {
		t.Fatalf("the record holds %d refusals; want 4", len(kept))
	}
	want := []struct{ class, cause string }{
		{"gate", "the change removes row/old from the plan without landing it: retire it with go run ./cmd/plan -retire"},
		{"verify", "verify: land: no check of row/do fails on an assertion"},
		{"rules", "rules: new sort.Slice (use slices.SortFunc) in internal/p/p.go"},
	}
	for index, refusal := range want {
		if kept[index].Class != refusal.class || kept[index].Cause != refusal.cause {
			t.Errorf("refusal %d is kept as %s by %q; want %s by %q", index, kept[index].Class, kept[index].Cause, refusal.class, refusal.cause)
		}
	}
	if !slices.Equal(kept[2].Rules, []string{"legacy-forms"}) {
		t.Errorf("the rules refusal names the rules %v; want legacy-forms", kept[2].Rules)
	}
	if wantLong := strings.TrimSpace(strings.TrimPrefix(long, "land: ")); kept[3].Cause != wantLong {
		t.Errorf("the long refusal's cause is %d bytes, %q; want its full first line %q", len(kept[3].Cause), kept[3].Cause, wantLong)
	}
}

func TestRefusalKeepsTheAssertion(t *testing.T) {
	t.Parallel()
	const failed = "example: TestCopies"
	const assertion = "copies_test.go:24: new duplicate"
	const count = "copies_test.go:30: " + testevidence.ShapeCountPrefix + "production_repeat=0"
	report := testevidence.GoTestReport{
		Failed:      []string{failed, "example"},
		Unfinished:  []string{"example: TestOther"},
		Diagnostics: []string{failed + ":\n    " + assertion + "\n    " + count + "\n", "example: TestOther:\n    other_test.go:1: stopping"},
	}
	refusal := Classify("row/do", "gate: land: test: "+testevidence.FailedTests+testevidence.Failures(report))
	if !strings.HasPrefix(refusal.Cause, editSaid+assertion+"; ") || strings.Contains(refusal.Cause, "TestOther") || !slices.Equal(refusal.By, []string{failed}) {
		t.Fatalf("wrong failure recorded: %+v", refusal)
	}
	if got := report.FailedAssertion("TestCopies"); got != "new duplicate" {
		t.Fatalf("failure diagnostic = %q", got)
	}
}

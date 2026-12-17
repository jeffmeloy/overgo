package landing

import (
	"slices"
	"testing"

	"overgo/internal/testcheck"
)

// TestRefusalsAreListedByTheRuleThatRefusedThem holds the worklist to the refusals the record keeps: two attempts
// refused by the style rule, one of whose refusals said its edit, are listed as the rule with 2 (1 with an edit), ahead
// of a test that failed once, and the refusal the record kept no cause for, as it kept none before
// session-leftovers/ended-session, is not listed. A refusal's failing tests of one package that failed more than one
// are one entry, the package's, as a record written before they were rolled up reads too, while a package whose one
// test failed, with its subtest, keeps the test's name (SQA-743: one refusal's 556 failing tests had been 556 entries).
func TestRefusalsAreListedByTheRuleThatRefusedThem(t *testing.T) {
	t.Parallel()
	const interrupted = "overgo/internal/p: TestWait (did not finish)"
	const failed = "overgo/internal/p: TestRead"
	for _, tc := range []struct {
		summary, want string
	}{
		{"overgo/internal/p, " + interrupted, "test"},
		{failed + ", overgo/internal/p, " + interrupted, failed},
	} {
		refusal := Classify("row/do", "gate: land: test: failed tests/packages: "+tc.summary)
		if !slices.Equal(refusal.By, []string{tc.want}) {
			t.Errorf("new refusal names %q, want %s", refusal.By, tc.want)
		}
		for _, by := range [][]string{nil, {"overgo/internal/p"}} {
			refusal.By = by
			if got := refusedBy(refusal); !slices.Equal(got, []string{tc.want}) {
				t.Errorf("stored refusal with %q names %q, want %s", by, got, tc.want)
			}
		}
	}
	root := t.TempDir()
	for _, refused := range []string{
		"gate: land: invariants: failed tests/packages: overgo/internal/p: TestPHolds, overgo/internal/p",
		"gate: land: rules: new Go style findings: internal/p/p.go:1: missing doc comment",
		"gate: land: rules: new Go style findings: internal/p/q.go:2: error text begins with capital letter; edit: start with a small letter",
		"gate: land: test: failed tests/packages: overgo/internal/q: TestA, overgo/internal/q: TestB/sub, overgo/internal/q: TestB, " +
			"overgo/internal/r: TestR/sub, overgo/internal/r: TestR, overgo/internal/q, overgo/internal/r",
	} {
		testcheck.Must(RecordRefusal(t.Context(), trunkAt(t, root), Classify("row/do", refused)))(t)
	}
	testcheck.Must(RecordRefusal(t.Context(), trunkAt(t, root), Refusal{Reference: "row/do", Class: "lanes"}))(t)
	testcheck.Must(RecordRefusal(t.Context(), trunkAt(t, root), Refusal{Reference: "row/do", Class: "lanes", Cause: "lanes: failed tests/packages: overgo/internal/q: TestC, overgo/internal/q: TestD",
		By: []string{"overgo/internal/q: TestC", "overgo/internal/q: TestD"}}))(t)
	listed := testcheck.Must(Worklist(trunkAt(t, root)))(t)
	got := make([][3]any, 0, len(listed))
	for _, item := range listed {
		got = append(got, [3]any{item.By, item.Refusals, item.Edits})
	}
	want := [][3]any{{"style", 2, 1}, {"overgo/internal/q", 2, 0}, {"overgo/internal/p: TestPHolds", 1, 0},
		{"overgo/internal/r: TestR/sub", 1, 0}, {"overgo/internal/r: TestR", 1, 0}}
	if !slices.Equal(got, want) {
		t.Fatalf("the worklist is %v, want %v", got, want)
	}
}

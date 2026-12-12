package main

import (
	"slices"
	"strings"
	"testing"

	"overgo/internal/landing"
	"overgo/internal/processlock"
	"overgo/internal/testcheck"
)

// TestChecksAreRankedByWhatTheyRefused holds the worklist to counting a dry run's refusal beside a commit attempt's,
// each by what made it (check-refusals/do). A change is tried in dry runs before its commit, so what refuses changes
// most refuses them there, and the worklist had counted attempts alone: on 2026-11-28 five rule failures were all a
// dry run's and it showed none. A dry run that went on past a failure names every stage that failed, and each is
// read: a style finding by its kind, and each test a stage's run failed, however long the list, where a cause cut to
// one line's length had ended inside the names. Status says each entry more than one refusal made, a package whose
// many tests two refusals failed as one, and counts the rest, which its record lists (SQA-743: a line an entry had
// printed 784, 564 of them one refusal's failing tests of one package). The loop command also refuses an argument no
// flag reads: rows given to it with spaces between them were read as the first and the rest dropped unsaid.
func TestChecksAreRankedByWhatTheyRefused(t *testing.T) {
	// Serial: status reads the plan of the folder it runs in.
	root, commitPlan := closingFixture(t, "")
	t.Chdir(root)
	commitPlan("row")
	dry := landing.Classify("row/do", "gate: land: rules: new Go style findings: internal/p/p.go:57:export-doc:Samples (exported declaration needs a name-led sentence; edit: write a comment that opens with `// Samples `, above line 57)\n"+
		"land: invariants: failed tests/packages: overgo/internal/webuilane: TestWebUIReviewRatchet, overgo/internal/repoanalysis: TestATestChecksAnErrorInOneCall, overgo/internal/webuilane\n"+
		"    review_test.go:141: silent fallbacks = 1, ceiling 0")
	dry.DryRun = true
	testcheck.Must(landing.RecordRefusal(t.Context(), trunkAt(t, root), dry))(t)
	attempt := testcheck.Must(landing.RecordRefusal(t.Context(), trunkAt(t, root), landing.Classify("row/do", "gate: land: test: failed tests/packages: overgo/internal/webuilane: TestWebUIReviewRatchet, overgo/internal/webuilane")))(t)
	if attempt.Recurrences != 0 {
		t.Fatalf("a commit attempt's first refusal counts %d before it, and the dry run's is none of them", attempt.Recurrences)
	}
	listed := testcheck.Must(landing.Worklist(trunkAt(t, root)))(t)
	got := make([][3]any, 0, len(listed))
	for _, item := range listed {
		got = append(got, [3]any{item.By, item.Refusals, item.DryRuns})
	}
	want := [][3]any{
		{"overgo/internal/webuilane: TestWebUIReviewRatchet", 2, 1},
		{"style export-doc", 1, 1},
		{"overgo/internal/repoanalysis: TestATestChecksAnErrorInOneCall", 1, 1},
	}
	if !slices.Equal(got, want) {
		t.Fatalf("the worklist is %v, want %v", got, want)
	}
	blowup := "gate: land: test: failed tests/packages: overgo/internal/cuda/executor: TestAdd, overgo/internal/cuda/executor: TestScale, overgo/internal/cuda/executor"
	for range 2 {
		testcheck.Must(landing.RecordRefusal(t.Context(), trunkAt(t, root), landing.Classify("other/do", blowup)))(t)
	}
	var said strings.Builder
	testcheck.NoError(t, writeStatus(t.Context(), root, trunkAt(t, root), &said))
	lines := strings.Split(said.String(), "\n")
	at := slices.IndexFunc(lines, func(line string) bool { return strings.HasPrefix(line, "refused ") })
	if at < 0 || !slices.Equal(lines[at:], []string{
		"refused by overgo/internal/webuilane: TestWebUIReviewRatchet: 2 (1 in dry runs, 1 said its edit); latest: " + attempt.Cause,
		"refused by overgo/internal/cuda/executor: 2 (0 in dry runs, 0 said its edit); latest: test: failed tests/packages: overgo/internal/cuda/executor: TestAdd, overgo/internal/cuda/executor: TestScale, overgo/internal/cuda/executor",
		"refused once: 2 more, listed in " + testcheck.Must(processlock.Status.Place(trunkAt(t, root)))(t),
		"",
	}) {
		t.Fatalf("status says\n%s\nwant the entries two refusals made, the package's failing tests as one, and the count of the rest last", said.String())
	}
	if err := run([]string{"-land", "row/do", "other/do"}); err == nil || !strings.Contains(err.Error(), "read by no flag") || !strings.Contains(err.Error(), "other/do") {
		t.Fatalf("a row given beside the flag's own ended with %v, want it refused by name", err)
	}
}

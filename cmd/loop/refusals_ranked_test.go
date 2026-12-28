package main

import (
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"overgo/internal/clioptions"
	"overgo/internal/jsonfile"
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
// flag reads: rows given to it with spaces between them were read as the first and the rest dropped unsaid. Each
// entry also says what its refusals were followed by, read from the trees the gate's runs kept: of 282 refusals whose
// row then landed, 71 were followed by a change to tests alone and 23 by none to Go at all (2026-12-23), and nothing
// said which checks those were.
func TestChecksAreRankedByWhatTheyRefused(t *testing.T) {
	// Serial: status reads the plan of the folder it runs in.
	root, commitPlan := closingFixture(t, "")
	t.Chdir(root)
	commitPlan("row")
	dry := landing.Classify("row/do", "gate: land: rules: new Go style findings: internal/p/p.go:57:export-doc:Samples (exported declaration needs a name-led sentence; edit: write a comment that opens with `// Samples `, above line 57)\n"+
		"land: invariants: failed tests/packages: overgo/internal/webuilane: TestWebUIReviewRatchet, overgo/internal/repoanalysis: TestATestChecksAnErrorInOneCall, overgo/internal/webuilane\n"+
		"    review_test.go:141: silent fallbacks = 1, ceiling 0")
	dry.DryRun = true
	// The fixture's trees: the plan alone, then a test beside it, then production code beside both.
	trees := []string{gitFixture(t, root, "rev-parse", "HEAD^{tree}")}
	for _, file := range []string{"p_test.go", "p.go"} {
		testcheck.WriteTextFile(t, root, file, "package p\n")
		gitFixture(t, root, "add", file)
		gitFixture(t, root, "commit", "-q", "-m", file)
		trees = append(trees, gitFixture(t, root, "rev-parse", "HEAD^{tree}"))
	}
	began := time.Date(2026, 12, 1, 0, 0, 0, 0, time.UTC)
	var runs []map[string]any
	ran := func(reference, outcome string, tree int) time.Time {
		started := began.Add(time.Duration(len(runs)) * time.Minute)
		runs = append(runs, map[string]any{"reference": reference, "started": started, "ended": started.Add(time.Second), "outcome": outcome, "tree": trees[tree]})
		return started
	}
	// The row's dry run is refused before its production code is written and its commit attempt at the tree that then
	// lands; the other row is refused twice at the plan alone and lands with a test and nothing else.
	dry.RunStarted = ran("row/do", "rules", 1)
	attempted := ran("row/do", "test", 2)
	ran("row/do", "landed", 2)
	others := []time.Time{ran("other/do", "test", 0), ran("other/do", "test", 0)}
	ran("other/do", "landed", 1)
	testcheck.Must(landing.RecordRefusal(t.Context(), trunkAt(t, root), dry))(t)
	testcheck.NoError(t, jsonfile.Write(filepath.Join(root, processlock.StateDirectory, processlock.LandingWaits.Name()), runs, clioptions.PrivateFileMode))
	second := landing.Classify("row/do", "gate: land: test: failed tests/packages: overgo/internal/webuilane: TestWebUIReviewRatchet, overgo/internal/webuilane")
	second.RunStarted = attempted
	attempt := testcheck.Must(landing.RecordRefusal(t.Context(), trunkAt(t, root), second))(t)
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
	for _, started := range others {
		other := landing.Classify("other/do", blowup)
		other.RunStarted = started
		testcheck.Must(landing.RecordRefusal(t.Context(), trunkAt(t, root), other))(t)
	}
	var said strings.Builder
	testcheck.NoError(t, writeStatus(t.Context(), root, trunkAt(t, root), &said))
	lines := strings.Split(said.String(), "\n")
	at := slices.IndexFunc(lines, func(line string) bool { return strings.HasPrefix(line, "refused ") })
	if at < 0 || !slices.Equal(lines[at:], []string{
		"refused by overgo/internal/webuilane: TestWebUIReviewRatchet: 2 (1 in dry runs, 1 said its edit; before landing 1 changed production, 0 tests alone, 1 neither); latest: " + attempt.Cause,
		"refused by overgo/internal/cuda/executor: 2 (0 in dry runs, 0 said its edit; before landing 0 changed production, 2 tests alone, 0 neither); latest: test: failed tests/packages: overgo/internal/cuda/executor: TestAdd, overgo/internal/cuda/executor: TestScale, overgo/internal/cuda/executor",
		"refused once: 2 more, listed in " + testcheck.Must(processlock.Status.Place(trunkAt(t, root)))(t),
		"",
	}) {
		t.Fatalf("status says\n%s\nwant the entries two refusals made, the package's failing tests as one, and the count of the rest last", said.String())
	}
	if err := run([]string{"-land", "row/do", "other/do"}); err == nil || !strings.Contains(err.Error(), "read by no flag") || !strings.Contains(err.Error(), "other/do") {
		t.Fatalf("a row given beside the flag's own ended with %v, want it refused by name", err)
	}
}

func TestWorklistReportsSameTreeRecoveryEvenOnce(t *testing.T) {
	t.Parallel()
	const note = "lanes passed on the same tree and base after failing fixture/p: TestMedia"
	var said strings.Builder
	testcheck.NoError(t, sayWorklist(&said, []landing.WorkItem{{By: "fixture/p: TestMedia", Refusals: 1, Recovered: note}}, "status.json"))
	if !strings.Contains(said.String(), note) {
		t.Errorf("missing recovery: %s", &said)
	}
}

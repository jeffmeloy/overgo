package landing

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"io"
	"io/fs"
	"maps"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"overgo/internal/clioptions"
	"overgo/internal/cuda/driver"
	"overgo/internal/plan"
	"overgo/internal/processlock"
	"overgo/internal/quietmachine"
	"overgo/internal/testcheck"
)

// TestRunTestsRecordsLaneReach holds -run-tests to keeping a lane test as the lanes' runs keep it, in one run
// (SQA-835): a test a declared lane lists runs alone and covered (RunLaneTest), and keeps its lane and its reads on its
// result and what it executed beside it, at the commit it ran, on the machine it ran on; a plain test beside it runs in
// the run's go test and keeps its result alone, as does a test of another package named as the lane test is, which the
// go test still runs; and a lane test a later run selects by a subtest alone keeps no result of that run. Run in the go
// test, uncovered, a lane test's pass had kept no reach, and the re-test had left TestModelJourneyFirstRun out for ever
// over a spawning mark of an older commit.
func TestRunTestsRecordsLaneReach(t *testing.T) {
	repo := t.TempDir()
	writeModule(t, repo, map[string]string{
		"go.mod":       "module fixture\n\ngo 1.26\n",
		"work/work.go": "package work\n\n// Double doubles.\nfunc Double(x int) int { return 2 * x }\n",
		"work/lane_test.go": "//go:build fixturelane\n\npackage work\n\nimport \"testing\"\n\n" +
			"func TestLaneDoubles(t *testing.T) {\n\tif Double(2) != 4 {\n\t\tt.Fatal(\"no\")\n\t}\n}\n\n" +
			"func TestLaneSplits(t *testing.T) {\n\tt.Run(\"one\", func(t *testing.T) { _ = Double(1) })\n\tt.Run(\"two\", func(t *testing.T) { _ = Double(2) })\n}\n",
		"work/plain_test.go":  "package work\n\nimport \"testing\"\n\nfunc TestPlain(t *testing.T) { _ = t.Name() }\n",
		"other/other_test.go": "package other\n\nimport \"testing\"\n\nfunc TestLaneDoubles(t *testing.T) { _ = t.Name() }\n",
	})
	git := fixtureGit(t, repo)
	git("init", "-q")
	git("add", "-A")
	git("commit", "-q", "-m", "base")
	head := git("rev-parse", "HEAD")
	ctx := withLanes(t.Context(), []lane{{name: "fixture-lane", tags: "fixturelane", find: func(string) ([]string, error) { return []string{"./work"}, nil }}})
	laneTest, splitTest, plainTest, namedAlike := "fixture/work TestLaneDoubles", "fixture/work TestLaneSplits", "fixture/work TestPlain", "fixture/other TestLaneDoubles"
	report, err := RunLikeLanding(ctx, RunLikeOptions{Repo: repo, Tags: "fixturelane", Log: io.Discard})
	if err != nil || !slices.Equal(report.Passed, []string{namedAlike, laneTest, splitTest, plainTest}) {
		t.Fatalf("the run passed %v (%v); want each test passed once", report.Passed, err)
	}
	results := testcheck.Must(plan.ReadTestResults(trunkAt(t, repo)))(t)
	reaches := testcheck.Must(plan.ReadTestReach(trunkAt(t, repo)))(t)
	for _, test := range []string{laneTest, splitTest} {
		if kept := results[test]; kept.Commit != head || kept.Lane != "fixture-lane" || kept.Reads == nil || kept.Failed {
			t.Errorf("%s's result is %+v; want its pass at %s in its lane, with what it read", test, kept, head)
		}
		if reach := reaches[test]; reach.Commit != head || reach.Machine != plan.MachineIdentity() || reach.Spawns ||
			!slices.Contains(slices.Collect(reach.Functions()), "work/work.go Double") {
			t.Errorf("%s's reach is %+v; want what it executed, Double among it, at %s on this machine", test, reach, head)
		}
	}
	for _, test := range []string{plainTest, namedAlike} {
		if kept := results[test]; kept.Commit != head || kept.Lane != "" || kept.Failed {
			t.Errorf("%s's result is %+v; want its pass at %s in no lane", test, kept, head)
		}
	}

	// A later commit's run of one of the lane test's subtests runs it as asked, and keeps no result of the whole test.
	testcheck.WriteTextFile(t, repo, "notes.txt", "later\n")
	git("add", "-A")
	git("commit", "-q", "-m", "later")
	report, err = RunLikeLanding(ctx, RunLikeOptions{Repo: repo, Packages: []string{"./work"}, Tags: "fixturelane", Run: "TestLaneSplits/one", Log: io.Discard})
	if err != nil || !slices.Equal(report.Passed, []string{splitTest}) {
		t.Fatalf("a run of one subtest passed %v (%v); want the test it selected passed", report.Passed, err)
	}
	if kept := testcheck.Must(plan.ReadTestResults(trunkAt(t, repo)))(t)[splitTest]; kept.Commit != head {
		t.Errorf("a run of one subtest kept %+v; want the whole test's result at %s left as it was", kept, head)
	}

	// The same test passes again, but neither its result nor its reach may replace
	// the earlier evidence when the checkout or purpose no longer matches.
	git("branch", "published", head)
	for _, why := range []string{"recording", "trunk", "uncommitted", "HEAD moved"} {
		t.Run(why, func(t *testing.T) {
			switch why {
			case "recording":
				t.Setenv(clioptions.RecordExactPinsEnvironment, "1")
			case "trunk":
				git("config", trunkBranchConfig, "refs/heads/published")
				defer git("config", "--unset", trunkBranchConfig)
			}
			// Discovery runs after the initial clean HEAD check.
			during := withLanes(t.Context(), []lane{{name: "fixture-lane", tags: "fixturelane", find: func(string) ([]string, error) {
				switch why {
				case "recording":
					t.Error("a recording run requested lane coverage")
				case "uncommitted":
					testcheck.WriteTextFile(t, repo, "dirty.txt", "changed")
					t.Cleanup(func() { testcheck.NoError(t, os.Remove(filepath.Join(repo, "dirty.txt"))) })
				case "HEAD moved":
					git("commit", "--allow-empty", "-q", "-m", "another checkout state")
				}
				return []string{"./work"}, nil
			}}})
			ran, err := RunLikeLanding(during, RunLikeOptions{Repo: repo, Packages: []string{"./work"}, Tags: "fixturelane", Run: "^TestLaneDoubles$"})
			if err != nil || !slices.Equal(ran.Passed, []string{laneTest}) || ran.Recorded != 0 || !strings.Contains(ran.Unkept, why) {
				t.Errorf("run = %+v (%v), want a diagnostic pass without credit for %s", ran, err, why)
			}
			trunk := trunkAt(t, repo)
			if testcheck.Must(plan.ReadTestResults(trunk))(t)[laneTest].Commit != head || testcheck.Must(plan.ReadTestReach(trunk))(t)[laneTest].Commit != head {
				t.Fatalf("%s replaced the committed evidence", why)
			}
		})
	}
}

// TestARunLikeALandingRecordsWhatItRan verifies tools-not-hands/run-like-a-landing:
// RunLikeLanding runs tests in the landing's stable environment (TMPDIR,
// driver identity, and OVERGO_CUDA_TEST=1 when Card is set), continues past the first failure without -failfast, and records both
// passing and failing results in test_passes.json under the commit it ran; and
// that a checkout holding uncommitted changes keeps nothing of what it ran,
// saying why, as its results kept under HEAD would read as HEAD's (SQA-684).
// A run on the card queues for the card's turn before go test starts
// (device-checks/turn): through a fake turn, a run queued and then let in
// starts its target once, after the release, its execution timed apart from
// its queue; one cancelled while queued starts nothing and records nothing; one
// whose deadline passes while queued says it was still queued, behind whom;
// a selection that runs no test is refused; and a run off the card never asks
// for the turn.
func TestARunLikeALandingRecordsWhatItRan(t *testing.T) {
	t.Parallel()
	repo := t.TempDir()
	writeModule(t, repo, map[string]string{
		"go.mod": "module fixture\n\ngo 1.26\n",
		"p/p_test.go": `package p

import (
	"os"
	"strings"
	"testing"
)

func TestFirstFails(t *testing.T) {
	if os.Getenv("` + driver.IdentityEnvironment + `") == "" {
		t.Fatal("missing driver identity")
	}
	if os.Getenv("OVERGO_CUDA_TEST") != "1" {
		t.Fatal("missing OVERGO_CUDA_TEST=1")
	}
	if !strings.Contains(os.Getenv("TMPDIR"), "overgo-gate-tmp") {
		t.Fatalf("TMPDIR=%q is not the landing temp dir", os.Getenv("TMPDIR"))
	}
	t.Fatal("expected failure")
}

func TestSecondStillRunsAndPasses(t *testing.T) {
	if os.Getenv("OVERGO_CUDA_TEST") != "1" {
		t.Fatal("missing OVERGO_CUDA_TEST=1")
	}
	if err := os.WriteFile("started.marker", nil, 0o600); err != nil {
		t.Fatal(err)
	}
}
`,
		".gitignore": "*.marker\n",
	})
	git := fixtureGit(t, repo)
	git("init", "-q")
	git("add", "-A")
	git("commit", "-q", "-m", "base")
	marker := filepath.Join(repo, "p", "started.marker")
	started := func() bool {
		_, statErr := os.Stat(marker)
		return statErr == nil
	}
	results := func() map[string]plan.TestResult { return testcheck.Must(plan.ReadTestResults(trunkAt(t, repo)))(t) }

	// Signal both causes only after machine admission, while the run is behind the card holder.
	for _, cause := range []error{context.Canceled, context.DeadlineExceeded} {
		turn := newQueuedTurn()
		ctx, cancel := context.WithCancelCause(t.Context())
		run := runLikeAsync(ctx, RunLikeOptions{Repo: repo, Packages: []string{"./p"}, Card: true, Turn: turn.CardTurn, Log: io.Discard})
		turn.awaitAsked(t, run)
		cancel(cause)
		ran := <-run
		if !errors.Is(ran.err, cause) || !strings.Contains(ran.err.Error(), "still queued") ||
			!strings.Contains(ran.err.Error(), turnHolderSaid) || !strings.Contains(ran.err.Error(), "never started") {
			t.Errorf("got %v, want %v while queued behind %q and never started", ran.err, cause, turnHolderSaid)
		}
		if ran.report.Commit != "" || ran.report.Executed != 0 || ran.report.Recorded != 0 || len(ran.report.Passed)+len(ran.report.Failed) != 0 || started() || len(results()) != 0 {
			t.Errorf("%v while queued returned %+v, started=%t, kept %v; want nothing started or kept", cause, ran.report, started(), results())
		}
		close(turn.let)
		<-turn.gave
		if turn.taken.Load() != 1 || turn.given.Load() != 1 || started() || len(results()) != 0 {
			t.Fatalf("%v: took the turn %d times, gave it %d times, started=%t, kept %v; want once each and nothing started or kept", cause, turn.taken.Load(), turn.given.Load(), started(), results())
		}
	}

	// Queued, then let in: the target starts once, holding the turn, and what is timed as its execution began after.
	turn := newQueuedTurn()
	var log bytes.Buffer
	queuedRun := runLikeAsync(t.Context(), RunLikeOptions{Repo: repo, Packages: []string{"./p"}, Card: true, Turn: turn.CardTurn, Log: &log})
	turn.awaitAsked(t, queuedRun)
	queuing := time.Now()
	if started() {
		t.Fatal("go test started while the run was queued for the card's turn")
	}
	waited := time.Since(queuing)
	letIn := time.Now()
	close(turn.let)
	ran := <-queuedRun
	report, err := ran.report, ran.err
	if turn.taken.Load() != 1 || turn.given.Load() != 1 || !started() {
		t.Fatalf("the run took the turn %d times, gave it %d times, started=%t; want once each and the target started", turn.taken.Load(), turn.given.Load(), started())
	}
	if report.Queued < waited || report.Executed <= 0 || report.Executed > time.Since(letIn) || !strings.Contains(log.String(), "queued") {
		t.Fatalf("report queued %s and executed %s; want the queue at least %s and the execution begun after the turn was let in (log %s)", report.Queued, report.Executed, waited, log.String())
	}
	if err == nil {
		t.Fatal("RunLikeLanding returned nil error despite failing test")
	}
	if !strings.Contains(log.String(), "expected failure") || !strings.Contains(err.Error(), "expected failure") {
		t.Fatalf("failing assertion text missing from log/error:\nlog=%s\nerr=%v", log.String(), err)
	}
	if !slices.Equal(report.Passed, []string{"fixture/p TestSecondStillRunsAndPasses"}) {
		t.Fatalf("report.Passed = %v; want TestSecondStillRunsAndPasses (must not stop at first failure)", report.Passed)
	}
	if !slices.Equal(report.Failed, []string{"fixture/p TestFirstFails"}) {
		t.Fatalf("report.Failed = %v; want TestFirstFails", report.Failed)
	}
	if report.Recorded != 2 || !strings.Contains(report.TempDir, "overgo-gate-tmp") {
		t.Fatalf("report = %+v; want Recorded=2 and landing TempDir", report)
	}
	kept := results()
	if passRes, ok := kept["fixture/p TestSecondStillRunsAndPasses"]; !ok || passRes.Failed {
		t.Fatalf("test_passes.json missing pass record: %+v", kept)
	}
	if failRes, ok := kept["fixture/p TestFirstFails"]; !ok || !failRes.Failed {
		t.Fatalf("test_passes.json missing fail record: %+v", kept)
	}
	if _, statErr := os.Stat(report.TempDir); statErr != nil {
		testcheck.NoError(t, statErr)
	}
	keptFile := testcheck.Must(os.ReadFile(filepath.Join(repo, processlock.StateDirectory, processlock.TestResults.Name())))(t)

	// A selection that runs no test is refused, and a run off the card never asks for the card's turn.
	unasked := CardTurn{Take: func(string, io.Writer) (func() error, error) {
		t.Error("a run off the card asked for the card's turn")
		return nil, errors.New("asked")
	}, Holders: func() ([]string, error) { return nil, nil }}
	empty, emptyErr := RunLikeLanding(t.Context(), RunLikeOptions{Repo: repo, Packages: []string{"./p"}, Run: "^TestNoneSuch$", Turn: unasked, Log: io.Discard})
	if emptyErr == nil || !strings.Contains(emptyErr.Error(), "ran no test") || empty.Recorded != 0 {
		t.Fatalf("a selection matching no test returned %+v, %v; want it refused, nothing kept", empty, emptyErr)
	}

	testcheck.WriteTextFile(t, repo, "p/extra_test.go", "package p\n\nimport \"testing\"\n\nfunc TestUncommitted(t *testing.T) {}\n")
	dirty, _ := RunLikeLanding(t.Context(), RunLikeOptions{Repo: repo, Packages: []string{"./p"}, Card: true, Turn: openTurn(), Log: io.Discard})
	if dirty.Recorded != 0 || dirty.Unkept == "" || !slices.Contains(dirty.Passed, "fixture/p TestUncommitted") ||
		string(testcheck.Must(os.ReadFile(filepath.Join(repo, processlock.StateDirectory, processlock.TestResults.Name())))(t)) != string(keptFile) {
		t.Fatalf("a run of a checkout holding uncommitted changes reported %+v and kept its results; want them run and none kept, saying why", dirty)
	}

	// Build/compile stderr is surfaced directly too, so a broken package never
	// needs a separate raw go test or go vet command to read the compiler error.
	broken := t.TempDir()
	writeModule(t, broken, map[string]string{
		"go.mod": "module broken\n\ngo 1.26\n",
		"b/b_test.go": `package b
import "testing"
func TestBroken(t *testing.T) { _ = missingSymbol }
`,
	})
	brokenGit := fixtureGit(t, broken)
	brokenGit("init", "-q")
	brokenGit("add", "-A")
	brokenGit("commit", "-q", "-m", "base")
	var buildLog bytes.Buffer
	_, buildErr := RunLikeLanding(t.Context(), RunLikeOptions{
		Repo:     broken,
		Packages: []string{"./b"},
		Log:      &buildLog,
	})
	if buildErr == nil || !strings.Contains(buildLog.String(), "undefined: missingSymbol") || !strings.Contains(buildErr.Error(), "undefined: missingSymbol") {
		t.Fatalf("build stderr missing compiler diagnostic:\nlog=%s\nerr=%v", buildLog.String(), buildErr)
	}
}

// turnHolderSaid is the holder a queuedTurn names, as a waiter reads it.
const turnHolderSaid = "process 4242 for a lane on the card"

// queuedTurn is a card's turn a test holds: Take says it was asked on asked and waits until let closes, and each
// release it hands out is counted in given and said on gave.
type queuedTurn struct {
	CardTurn
	asked, gave  chan struct{}
	let          chan struct{}
	taken, given atomic.Int32
}

// newQueuedTurn is a queuedTurn its test has not yet let in.
func newQueuedTurn() *queuedTurn {
	turn := &queuedTurn{asked: make(chan struct{}, 1), gave: make(chan struct{}, 1), let: make(chan struct{})}
	turn.CardTurn = CardTurn{
		Take: func(string, io.Writer) (func() error, error) {
			turn.asked <- struct{}{}
			<-turn.let
			turn.taken.Add(1)
			return func() error {
				turn.given.Add(1)
				turn.gave <- struct{}{}
				return nil
			}, nil
		},
		Holders: func() ([]string, error) { return []string{turnHolderSaid}, nil },
	}
	return turn
}

// awaitAsked waits until the run asks for the turn, failing where the run ends without asking: it started its target
// without queueing for the card.
func (turn *queuedTurn) awaitAsked(t *testing.T, run <-chan ranLike) {
	t.Helper()
	select {
	case <-turn.asked:
	case ran := <-run:
		t.Fatalf("the run on the card ended without queueing for the card's turn: %+v, %v", ran.report, ran.err)
	}
}

// openTurn is a card's turn no one holds, taken at once.
func openTurn() CardTurn {
	turn := newQueuedTurn()
	close(turn.let)
	return turn.CardTurn
}

// ranLike is what RunLikeLanding returned.
type ranLike struct {
	report RunLikeReport
	err    error
}

// runLikeAsync runs RunLikeLanding beside its caller, which can then hold or let in the run's turn.
func runLikeAsync(ctx context.Context, opts RunLikeOptions) <-chan ranLike {
	done := make(chan ranLike, 1)
	go func() {
		report, err := RunLikeLanding(ctx, opts)
		done <- ranLike{report, err}
	}()
	return done
}

// TestARunLikeALandingKeepsAPassingTestsOutput verifies run-tests-keep-output/do: a test loop -run-tests runs keeps
// what it said, its subtests' included, in the trunk's process state though it passed, at a path the run's log and its
// JSON report name, so a passing experiment's measurements outlive the run; a later run of the test keeps its own
// output alone, and a test the checkout no longer holds keeps none, as its result is dropped from the records.
func TestARunLikeALandingKeepsAPassingTestsOutput(t *testing.T) {
	t.Parallel()
	repo := t.TempDir()
	measures := `package p

import (
	"os"
	"testing"
)

func TestMeasures(t *testing.T) {
	value, err := os.ReadFile("value.txt")
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("measured %s", value)
	t.Run("part", func(t *testing.T) { t.Log("the part measured too") })
}
`
	other := "package p\n\nimport \"testing\"\n\nfunc TestOther(t *testing.T) { t.Log(\"other said\") }\n"
	writeModule(t, repo, map[string]string{"go.mod": "module fixture\n\ngo 1.26\n", "p/measures_test.go": measures, "p/other_test.go": other, "p/value.txt": "first"})
	git := fixtureGit(t, repo)
	git("init", "-q")
	git("add", "-A")
	git("commit", "-q", "-m", "base")
	state := filepath.Join(repo, processlock.StateDirectory)
	// kept runs ./p at the checkout's commit and returns the file of the trunk's process state that holds said, which
	// the run's log and its JSON report name.
	kept := func(said string) string {
		t.Helper()
		var log bytes.Buffer
		report, err := RunLikeLanding(t.Context(), RunLikeOptions{Repo: repo, Packages: []string{"./p"}, Log: &log})
		if err != nil || report.Recorded == 0 {
			t.Fatalf("the run returned %+v, %v; want its passes recorded", report, err)
		}
		var holding []string
		testcheck.NoError(t, filepath.WalkDir(state, func(path string, entry fs.DirEntry, err error) error {
			if err == nil && !entry.IsDir() && strings.Contains(string(testcheck.Must(os.ReadFile(path))(t)), said) {
				holding = append(holding, path)
			}
			return err
		}))
		if len(holding) != 1 {
			t.Fatalf("the trunk's process state holds %q in %v; want one file to keep the passing test's output", said, holding)
		}
		var fields map[string]any
		testcheck.NoError(t, json.Unmarshal(testcheck.Must(json.Marshal(report))(t), &fields))
		named := slices.ContainsFunc(slices.Collect(maps.Values(fields)), func(value any) bool {
			path, isPath := value.(string)
			return isPath && path != "" && strings.HasPrefix(holding[0], path) && strings.Contains(log.String(), path)
		})
		if !named {
			t.Fatalf("neither the report %+v nor the log %s names where %s is kept", report, log.String(), holding[0])
		}
		return holding[0]
	}
	first := kept("measured first")
	if said := string(testcheck.Must(os.ReadFile(first))(t)); !strings.Contains(said, "the part measured too") || strings.Contains(said, "other said") {
		t.Fatalf("TestMeasures's output is %q; want its subtest's lines and no other test's", said)
	}
	writeModule(t, repo, map[string]string{"p/value.txt": "second"})
	git("commit", "-q", "-am", "second")
	if again := kept("measured second"); again != first || strings.Contains(string(testcheck.Must(os.ReadFile(again))(t)), "measured first") {
		t.Fatalf("a second run kept its output in %s beside the first run's; want %s to hold the last run's alone", again, first)
	}
	git("rm", "-q", "p/measures_test.go")
	git("commit", "-q", "-m", "drop TestMeasures")
	kept("other said")
	if _, err := os.Stat(first); !errors.Is(err, fs.ErrNotExist) {
		t.Fatalf("the output of TestMeasures, which the checkout no longer holds, is still kept at %s (%v)", first, err)
	}
}

func TestRunTestsSelectsPlaybackDeadlines(t *testing.T) {
	// Serial: use an isolated machine name and no inherited hold.
	t.Setenv(quietmachine.TestEnvironment, testcheck.MachineName("direct-playback"))
	t.Setenv(quietmachine.HeldEnvironment, "")
	t.Setenv(quietmachine.WorkflowRecord, "")
	repo := t.TempDir()
	writeModule(t, repo, map[string]string{
		"go.mod": "module fixture\n\ngo 1.26\n",
		"internal/server/avatar_test.go": `//go:build modeltest

package server

import "testing"

func TestLocalAvatarLiveSpeech(t *testing.T) {}
func TestNeighbor(t *testing.T) {}
`,
	})
	for _, test := range []struct {
		packages  []string
		tags, run string
		want      bool
	}{
		{nil, "modeltest", "", true},
		{[]string{"./internal/..."}, "cudatest,modeltest", "^TestLocalAvatarLiveSpeech$/long", true},
		{[]string{"fixture/internal/server"}, "modeltest", "LiveSpeech", true},
		{[]string{"./internal/server"}, "modeltest", "^TestNeighbor$", false},
		{[]string{"./internal/media"}, "modeltest", "", false},
		{nil, "cudatest", "", false},
	} {
		opts := RunLikeOptions{Repo: repo, Packages: test.packages, Tags: test.tags, Run: test.run}
		stop := errors.New("stop at card admission")
		var hold string
		opts.Card = true
		opts.Turn.Take = func(string, io.Writer) (func() error, error) {
			hold, _, _ = strings.Cut(quietmachine.Status(quietmachine.Current()), " ")
			return nil, stop
		}
		_, err := RunLikeLanding(t.Context(), opts)
		want := quietmachine.HeldShared
		if test.want {
			want = quietmachine.HeldExclusive
		}
		if !errors.Is(err, stop) || hold != want || quietmachine.Status(quietmachine.Current()) != "" {
			t.Errorf("playback selection %+v: got %q, %v, want %q and release", test, hold, err, want)
		}
	}
}

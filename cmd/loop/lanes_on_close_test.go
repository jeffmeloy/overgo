package main

import (
	"bytes"
	"errors"
	"io"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"overgo/internal/dataroot"
	"overgo/internal/landing"
	"overgo/internal/plan"
	"overgo/internal/processlock"
	"overgo/internal/testcheck"
)

// closingFixture is a repository whose plan a commit rewrites: it answers the repository, which keeps roots as its data
// roots, and a function that commits a plan of the rows named, a step each, and answers the commit.
func closingFixture(t *testing.T, roots string) (string, func(rows ...string) string) {
	t.Helper()
	root := t.TempDir()
	gitFixture(t, root, "init", "-q", "-b", "master")
	testcheck.NoError(t, os.WriteFile(filepath.Join(root, dataroot.ConfigFile), []byte(roots), 0o600))
	return root, func(rows ...string) string {
		document := plan.Plan{Campaign: "lanes", Lane: "master-lead"}
		for _, row := range rows {
			document.Items = append(document.Items, plan.Item{ID: row, Title: "Row " + row, Steps: []plan.Step{{ID: "do", Title: "Do " + row, Verify: "go test ./" + row}}})
		}
		testcheck.NoError(t, os.MkdirAll(filepath.Join(root, "docs"), 0o755))
		testcheck.NoError(t, plan.Save(filepath.Join(root, filepath.FromSlash(plan.Path)), document))
		gitFixture(t, root, "add", plan.Path)
		gitFixture(t, root, "commit", "-q", "-m", "plan of "+strings.Join(rows, ", "))
		return gitFixture(t, root, "rev-parse", "HEAD")
	}
}

// TestACheckoutThatPutsTheCardOffStartsNoRun holds a checkout that puts the card off (landing.DeferCardEnvironment, the
// owner's direction of 2026-11-25 for a clone that works beside the trunk's checkout while that one holds the card): a
// commit that closes a row there names the commit the cycle's lanes are due at, keeps it where a later run reads it,
// and starts no run; the setting is read from the session's environment or from the checkout's configuration.
func TestACheckoutThatPutsTheCardOffStartsNoRun(t *testing.T) {
	root, commitPlan := closingFixture(t, `{"models": "C:/fixture/models"}`)
	commitPlan("kept", "closing")
	closed := commitPlan("kept")
	said := testcheck.Must(lanesOnClose(root, "closing/do", closed, nil))(t)
	if !strings.Contains(said, "closing closed") || !strings.Contains(said, closed[:12]) || !strings.Contains(said, "no run starts") || !strings.Contains(said, "-lanes-due") {
		t.Fatalf("a close in a checkout that puts the card off said %q; want the row, its commit, that no run starts and the command that runs them", said)
	}
	due, _, err := lanesRecords(filepath.Join(root, processlock.StateDirectory))
	if err != nil || due.Commit != closed || !slices.Equal(due.Rows, []string{"closing"}) {
		t.Fatalf("the commit kept as due reads %+v (%v); want %s for the row closing", due, err, closed)
	}
	// Set here and never assumed: in a checkout that puts the card off, a commit's tools have the setting at 1.
	t.Setenv(landing.DeferCardEnvironment, "")
	if deferred, err := cardDeferred(); err != nil || deferred {
		t.Fatalf("a checkout with the setting empty reads as putting the card off (%t, %v)", deferred, err)
	}
	t.Setenv(landing.DeferCardEnvironment, "1")
	if deferred, err := cardDeferred(); err != nil || !deferred {
		t.Fatalf("a checkout with the setting at 1 does not read as putting the card off (%t, %v)", deferred, err)
	}
}

// TestARowsClosingRunsTheLanesAtItsCommit holds a row's closing commit to running the cycle's lanes at that commit
// (lanes-on-close): a landing that leaves its row open runs none; one that closes it names its commit and starts a
// runner, which runs the lanes in the lanes checkout moved to that commit; a close while they run starts no second
// runner, and the runner, once its run ends, starts the next, built from the trunk, which runs the lanes at it (each run
// supervised by its own commit's runner, lanes-runner-current), a run that failed being said; a runner started while
// another holds the lanes runs nothing. Nothing had run the lanes while the plan held rows, and two of five failed 66
// commits after their last run. Each run finds the trunk's data roots in its checkout, as the tests it runs read them:
// the replay test found none in the lanes checkout (lanes-roots).
func TestARowsClosingRunsTheLanesAtItsCommit(t *testing.T) {
	t.Parallel()
	const roots = `{"models": "C:/fixture/models"}`
	root, commitPlan := closingFixture(t, roots)
	commitPlan("kept", "closing", "later")
	first := commitPlan("kept", "later")
	second := commitPlan("kept")

	starts := 0
	start := func() error { starts++; return nil }
	said := testcheck.Must(lanesOnClose(root, "kept/do", first, start))(t)
	if said != "" || starts != 0 {
		t.Fatalf("a landing that left its row open said %q and started %d runners; want neither", said, starts)
	}
	said = testcheck.Must(lanesOnClose(root, "closing/do", first, start))(t)
	if starts != 1 || !strings.Contains(said, "closing closed") || !strings.Contains(said, first[:12]) {
		t.Fatalf("the landing that closed a row said %q and started %d runners; want one, at its commit", said, starts)
	}

	checkout := testcheck.Must(filepath.Abs(filepath.Join(root, processlock.StateDirectory, lanesCheckout)))(t)
	var ran []string
	var output bytes.Buffer
	run := func(at string) error {
		if at != checkout {
			t.Errorf("the lanes ran in %s; want the lanes checkout %s", at, checkout)
		}
		ran = append(ran, gitFixture(t, at, "rev-parse", "HEAD"))
		if _, err := os.Stat(filepath.Join(at, dataroot.ConfigFile)); !errors.Is(err, os.ErrNotExist) {
			t.Errorf("the lanes checkout copied %s (%v); want resolved roots via env instead", dataroot.ConfigFile, err)
		}
		if len(ran) > 1 {
			return nil
		}
		// While the lanes run: a second runner runs nothing, and a close starts none.
		testcheck.NoError(t, runLanesDue(root, io.Discard, func(string) error { return errors.New("a second runner ran the lanes") }, start))
		closing := testcheck.Must(lanesOnClose(root, "later/do", second, start))(t)
		if starts != 1 || !strings.Contains(closing, "once the run going there ends") {
			t.Errorf("a close while the lanes ran said %q and started %d runners in all; want the one, and its run after", closing, starts)
		}
		return errors.New("the device lane did not pass")
	}
	testcheck.NoError(t, runLanesDue(root, &output, run, start))
	if !slices.Equal(ran, []string{first}) || starts != 2 {
		t.Fatalf("the first runner ran the lanes at %q and %d runners were started in all; want it to run its own commit %s alone and start the next for the later one",
			ran, starts, first)
	}
	if !strings.Contains(output.String(), "did not pass: the device lane did not pass") || !strings.Contains(output.String(), "the runner built from the trunk runs it") {
		t.Fatalf("the runner said:\n%s\nwant its run's failure, and the later commit left to the runner it started", output.String())
	}
	// The runner it started, built from the trunk, runs the later commit.
	testcheck.NoError(t, runLanesDue(root, &output, run, start))
	if !slices.Equal(ran, []string{first, second}) || starts != 2 {
		t.Fatalf("the lanes ran at %q, %d runners started; want the closing commits %q, in turn, each by its own runner", ran, starts, []string{first, second})
	}
	output.Reset()
	testcheck.NoError(t, runLanesDue(root, &output, func(string) error { return errors.New("the lanes ran again at a commit they ran at") }, start))
	if output.Len() != 0 {
		t.Fatalf("a runner with no newer commit due said:\n%s\nwant nothing run", output.String())
	}
}

// TestAnInterruptedLanesRunRemainsDue holds runLanesDue to SQA-551: a runner that aborts before reaching a verdict
// leaves the commit due so the next runner executes it again, whereas once a run reaches a verdict it is not rerun.
func TestAnInterruptedLanesRunRemainsDue(t *testing.T) {
	t.Parallel()
	root, commitPlan := closingFixture(t, `{"models": "C:/fixture/models"}`)
	commitPlan("kept", "closing")
	closed := commitPlan("kept")
	testcheck.Must(lanesOnClose(root, "closing/do", closed, func() error { return nil }))(t)

	// Simulate a runner killed mid-run before returning a verdict.
	var panicked any
	func() {
		defer func() { panicked = recover() }()
		_ = runLanesDue(root, io.Discard, func(string) error {
			panic("simulated scope teardown")
		}, func() error { return nil })
	}()
	if panicked == nil {
		t.Fatal("simulated abort did not interrupt runLanesDue")
	}

	// Because the interrupted run reached no verdict, the next runner must run the commit again.
	runs := 0
	testcheck.NoError(t, runLanesDue(root, io.Discard, func(string) error {
		runs++
		return nil
	}, func() error { return nil }))
	if runs != 1 {
		t.Fatalf("next runner ran %d times after interrupted run; want 1", runs)
	}

	// Once a verdict is recorded, a subsequent runner does nothing for the same commit.
	testcheck.NoError(t, runLanesDue(root, io.Discard, func(string) error {
		runs++
		return nil
	}, func() error { return nil }))
	if runs != 1 {
		t.Fatalf("runner reran commit %d times after verdict; want 1 total", runs)
	}
}

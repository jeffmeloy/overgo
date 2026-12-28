package landing

import (
	"errors"
	"fmt"
	"io"
	"io/fs"
	"path/filepath"
	"runtime"
	"strings"
	"sync"
	"testing"
	"time"

	"overgo/internal/jsonfile"
	"overgo/internal/processlock"
	"overgo/internal/quietmachine"
	"overgo/internal/testcheck"
)

// firstWrite is a log that says when it is first written to.
type firstWrite struct{ written func() }

func (w firstWrite) Write(data []byte) (int, error) {
	w.written()
	return len(data), nil
}

// TestLandingRecordsItsWaitsByCause holds each run of the gate to a record,
// in its checkout's process state, of where its time went. A preflight that
// passes, one a stage refuses, a landing whose trunk moves under it and a
// landing that lands each leave one: how the run ended, how long the tree was
// blocked, and the time of each stage that ran. The waits are recorded by what
// was waited for: a landing that finds a timed measurement running records
// how long it waited for it.
func TestLandingRecordsItsWaitsByCause(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	fixture := newRowFixture(t, map[string]string{"a.txt": "base\n", "internal/p/p.go": "// Package p is the fixture.\npackage p\n"})
	fixture.commitPlan(rowPlan([2]string{"do", "true"}, [2]string{"refused", "false"}, [2]string{"moved", "git -C \"$(git rev-parse --path-format=absolute --git-common-dir)/..\" commit --allow-empty -q -m moved"}))
	message := []byte("Change the fixture\n\nCause: the fixture needs a change.\nPredicted effect: first-output holds.\n")
	recorded := func() []spent {
		t.Helper()
		var runs []spent
		if err := jsonfile.Decode(filepath.Join(fixture.repo, processlock.StateDirectory, processlock.LandingWaits.Name()), &runs); err != nil && !errors.Is(err, fs.ErrNotExist) {
			t.Fatal(err)
		}
		return runs
	}
	for _, run := range []struct {
		reference, outcome string
		preflight          bool
		stages             []string
	}{
		{"row/do", outcomePreflight, true, []string{"format", "fix", "rules", "form", "vet", "derive", "invariants", "verify"}},
		// A dry run whose step's check fails goes on to the stages after it (dry-run-all/do), and is recorded as ended
		// in the check.
		{"row/refused", "verify", true, []string{"format", "fix", "rules", "form", "vet", "derive", "verify", "invariants"}},
		{"row/moved", outcomeConflict, false, []string{"format", "fix", "rules", "form", "vet", "derive", "invariants", "test", "lanes", "verify"}},
		{"row/do", outcomeLanded, false, []string{"format", "fix", "rules", "form", "vet", "derive", "invariants", "test", "lanes", "verify"}},
	} {
		fixture.write("a.txt", "changed for "+run.outcome+"\n")
		before := len(recorded())
		_, err := Run(ctx, Options{Repo: fixture.repo, Ref: run.reference, Message: message, Log: io.Discard, Preflight: run.preflight})
		if refused := run.outcome != outcomePreflight && run.outcome != outcomeLanded; (err != nil) != refused {
			t.Fatalf("%s as %s: %v", run.reference, run.outcome, err)
		}
		runs := recorded()
		if len(runs) != before+1 {
			t.Fatalf("%s as %s left %d records where there were %d, want one more", run.reference, run.outcome, len(runs), before)
		}
		last := runs[len(runs)-1]
		blocked := last.Ended.Sub(last.Started)
		if last.Reference != run.reference || last.Outcome != run.outcome || blocked <= 0 || len(last.Stages) != len(run.stages) {
			t.Fatalf("the run of %s is recorded as %+v, want it to have ended as %q after the stages %v", run.reference, last, run.outcome, run.stages)
		}
		var staged time.Duration
		for _, stage := range run.stages {
			wall, ran := last.Stages[stage]
			if !ran {
				t.Fatalf("the run of %s as %s records the stages %v, want %s among them", run.reference, run.outcome, last.Stages, stage)
			}
			staged += wall
		}
		if staged <= 0 || staged > blocked {
			t.Fatalf("the stages of %s as %s took %s of a run that blocked the tree for %s", run.reference, run.outcome, staged, blocked)
		}
	}

	// A landing that finds a timed measurement running waits for it, and the
	// wait is its record's.
	machine := testcheck.MachineName("landing-waits")
	measuring, _, err := quietmachine.Await(ctx, machine, true, noWait)
	testcheck.NoError(t, err)
	waiting := make(chan struct{})
	l := &landing{Options: Options{Log: firstWrite{sync.OnceFunc(func() { close(waiting) })}}}
	var group sync.WaitGroup
	group.Go(func() {
		<-waiting
		// The measurement ends once the clock the landing reads has moved: this
		// host's clock ticks, and a wait within one tick reads as none.
		for began := time.Now(); !time.Now().After(began); {
			runtime.Gosched()
		}
		if err := measuring(); err != nil {
			t.Error(err)
		}
	})
	release := testcheck.Must(l.holdQuiet(ctx, machine))(t)
	group.Wait()
	testcheck.NoError(t, release())
	if l.spent.Measurement <= 0 {
		t.Fatalf("a landing that waited for a timed measurement recorded a wait of %s", l.spent.Measurement)
	}
}

func TestSameTreeRecoveryNamesFailedTest(t *testing.T) {
	t.Parallel()
	for _, change := range []string{"same", "tree", "base", "stage", "missing", "skipped", "overlap"} {
		t.Run(change, func(t *testing.T) {
			t.Parallel()
			f := newRowFixture(t, nil)
			var log strings.Builder
			l := &landing{home: trunkAt(t, f.repo), Options: Options{Repo: f.repo, Ref: "row/do", Log: &log}}
			at := time.Now()
			l.spent = spent{Reference: l.Ref, Kind: kindCommit, Started: at, Ended: at.Add(time.Second), Tree: "same", Base: "parent", Outcome: "test", Stages: map[string]time.Duration{"test": time.Second}}
			if change == "missing" {
				l.spent.Base = ""
			}
			r := Classify(l.Ref, "land: test: failed tests/packages: fixture/p: TestForgotten, fixture/p")
			r.RunStarted = at
			testcheck.Must(RecordRefusal(t.Context(), l.home, r))(t)
			l.writeSpent(t.Context())
			stage := "test"
			switch change {
			case "tree":
				l.spent.Tree = "edited"
			case "base":
				l.spent.Base = "new"
			case "stage":
				stage = "verify"
			}
			l.spent.Started = l.spent.Ended.Add(time.Second)
			if change == "overlap" {
				l.spent.Started = at.Add(time.Millisecond)
			}
			l.spent.Ended = l.spent.Started.Add(time.Second)
			l.spent.Stages = map[string]time.Duration{stage: time.Second}
			l.spent.Outcome = "invariants"
			if change != "skipped" {
				l.reportStage(stage, time.Second)
			}
			l.writeSpent(t.Context())
			items := testcheck.Must(Worklist(l.home))(t)
			if len(items) != 1 || items[0].Refusals != 1 || strings.Contains(log.String(), "fixture/p: TestForgotten") != (change == "same") ||
				strings.Contains(fmt.Sprint(items[0]), "passed on the same tree and base") != (change == "same") {
				t.Errorf("unexpected recovery in %q or %+v", log.String(), items)
			}
		})
	}
}

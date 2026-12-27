package landing

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"testing"

	"overgo/internal/plan"
	"overgo/internal/testcheck"
)

// overrunLog is a landing's log that keeps what it is told and says once when the undo run is said to outlast twice
// its run with the change.
type overrunLog struct {
	mu   sync.Mutex
	said strings.Builder
	told chan struct{}
	tell func()
}

// newOverrunLog is an overrunLog that has said nothing.
func newOverrunLog() *overrunLog {
	o := &overrunLog{told: make(chan struct{})}
	o.tell = sync.OnceFunc(func() { close(o.told) })
	return o
}

func (o *overrunLog) Write(p []byte) (int, error) {
	o.mu.Lock()
	defer o.mu.Unlock()
	if strings.Contains(string(p), "it may wait on what only the change sends") {
		o.tell()
	}
	return o.said.Write(p)
}

func (o *overrunLog) String() string {
	o.mu.Lock()
	defer o.mu.Unlock()
	return o.said.String()
}

// TestAnUndoRunThatOutlastsTwiceItsPassingWallIsSaid holds the undo run to saying a check's run without the change
// that outlasts twice its run with it (waiter-bound/do): on 2026-11-15 turn-holder/do's undo run of
// TestAWaiterSaysEachNewHolder, the waiter restored without its watch, waited on a line the watch never sent and held
// the gate 32 minutes before its probes were found and ended by hand; inside the machine no clock ends work, so the
// clock says it. The fixture's code before the change waits for a file only the test makes, and its change returns
// at once: the check passes with the change, the landing says, at twice that wall, that the run without it may wait on
// what only the change sends and in which tree; the test then makes the file, the run fails on its assertion, and the
// change lands with that failure as its undo evidence.
func TestAnUndoRunThatOutlastsTwiceItsPassingWallIsSaid(t *testing.T) {
	t.Parallel()
	waitingUndo(t, false)
}

func waitingUndo(t *testing.T, interrupt bool) {
	t.Helper()
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	goOn := filepath.Join(t.TempDir(), "go-on")
	before := "package p\n\nimport (\n\t\"errors\"\n\t\"os\"\n\t\"time\"\n)\n\n" +
		"func wait() error {\n\tfor {\n\t\tif _, err := os.Stat(" + strconv.Quote(goOn) + "); err == nil {\n" +
		"\t\t\treturn errors.New(\"waited for the file the test makes\")\n\t\t}\n\t\ttime.Sleep(time.Millisecond)\n\t}\n}\n"
	fixture := newRowFixture(t, map[string]string{"internal/p/p.go": before})
	editPlan(t, fixture, func(document *plan.Plan) {
		document.Items[0].Steps[0].Verify = "go test ./internal/p -run '^TestA$' -count=1"
	})
	fixture.git("add", "-A")
	fixture.git("commit", "-q", "-m", "the row's check")
	fixture.write("internal/p/p.go", strings.Replace(before, "func wait() error {\n", "func wait() error {\n\tif true {\n\t\treturn nil\n\t}\n", 1))
	fixture.write("internal/p/p_test.go", "package p\n\nimport \"testing\"\n\nfunc TestA(t *testing.T) {\n\tif err := wait(); err != nil {\n\t\tt.Fatal(err)\n\t}\n}\n")
	log := newOverrunLog()
	landed := make(chan error, 1)
	go func() {
		_, err := Run(ctx, Options{Repo: fixture.repo, Ref: "row/do", Log: log,
			Message: []byte("Change the fixture\n\nCause: the fixture needs a change.\nPredicted effect: first-output holds.\n")})
		landed <- err
	}()
	// The landing cannot end before the test makes the file, so its word is all there is to wait for. No clock of the
	// test's bounds the wait: ten times the check's run with the change, 2.1 s, ran out on 2026-12-11 while a loaded
	// machine was still making the undo run's tree, and refused linux-integrity/scratch. A gate that says nothing
	// holds the test until the suite's own timeout names it.
	select {
	case <-log.told:
	case err := <-landed:
		t.Fatalf("the landing ended %v before saying its undo run outlasted twice its run with the change:\n%s", err, log.String())
	}
	if said := log.String(); !strings.Contains(said, "twice the") || !strings.Contains(said, "undone-0") {
		t.Errorf("the landing said its undo run outlasted its bound without the bound or the tree it runs in:\n%s", said)
	}
	if interrupt {
		cancel()
		err := <-landed
		if !errors.Is(err, context.Canceled) || !strings.Contains(err.Error(), "land: verify:") || strings.Contains(log.String(), "has no undo evidence") || strings.Contains(log.String(), "verify ok") {
			t.Fatalf("cancelled verification continued or changed stage: %v\n%s", err, log.String())
		}
		return
	}
	testcheck.NoError(t, os.WriteFile(goOn, nil, 0o600))
	if err := <-landed; err != nil {
		t.Fatalf("once the wait ended the landing ended %v; want it landed:\n%s", err, log.String())
	}
	if body := fixture.git("log", "-1", "--format=%B"); !strings.Contains(body, "fails: ") || strings.Contains(body, "Undo-Evidence: none") {
		t.Errorf("the landed commit does not hold the undo run's failure as its evidence:\n%s", body)
	}
}

package landing

import (
	"context"
	"errors"
	"io"
	"io/fs"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"overgo/internal/plan"
	"overgo/internal/quietmachine"
	"overgo/internal/testcheck"
)

// quietTestMachine is the machine these tests share among themselves, not the host's own,
// so a cycle measuring on this machine never waits for a test.
var quietTestMachine = testcheck.MachineName("quiet-machine")

// noWait is the notice of a wait the tests have no use for.
func noWait() {}

// TestATimedMeasurementAndALandingNeverRunTogether holds the quiet machine's two sides: landings
// share it, a timed measurement takes it alone, and each side finds the other busy until it
// releases, which wakes the one waiting. A cycle's timed cell and a landing's builds and
// tests are then never beside one another, so the cell reads the model's time. A side that
// finds the machine busy says so when it starts waiting, not when it stops.
func TestATimedMeasurementAndALandingNeverRunTogether(t *testing.T) {
	ctx := t.Context()
	first, waited, err := quietmachine.Await(ctx, quietTestMachine, false, noWait)
	if err != nil || waited != 0 {
		t.Fatalf("a landing on a free machine = (%v, %v), want it admitted at once", waited, err)
	}
	second, waited, err := quietmachine.Await(ctx, quietTestMachine, false, noWait)
	if err != nil || waited != 0 {
		t.Fatalf("a second landing = (%v, %v), want it to share the machine with the first", waited, err)
	}

	// A measurement waits for both landings and starts only once both have ended.
	var landings atomic.Int32
	landings.Store(2)
	waiting := make(chan struct{})
	var group sync.WaitGroup
	group.Go(func() {
		release, _, err := quietmachine.Await(ctx, quietTestMachine, true, func() { close(waiting) })
		if err != nil {
			t.Error(err)
			return
		}
		defer release()
		if running := landings.Load(); running != 0 {
			t.Errorf("a timed measurement started with %d landings running", running)
		}
	})
	<-waiting
	for _, release := range []func() error{first, second} {
		landings.Add(-1)
		testcheck.NoError(t, release())
	}
	group.Wait()

	// And the other way: no landing starts while a measurement runs.
	measuring, _, err := quietmachine.Await(ctx, quietTestMachine, true, noWait)
	testcheck.NoError(t, err)
	var measured atomic.Bool
	measured.Store(true)
	waiting = make(chan struct{})
	group.Go(func() {
		release, _, err := quietmachine.Await(ctx, quietTestMachine, false, func() { close(waiting) })
		if err != nil {
			t.Error(err)
			return
		}
		defer release()
		if measured.Load() {
			t.Error("a landing started while a timed measurement was running")
		}
	})
	<-waiting
	measured.Store(false)
	testcheck.NoError(t, measuring())
	group.Wait()
}

// TestAMeasurementUnderALandingDoesNotWaitForIt rejects a shared parent without trying to upgrade its lock.
func TestAMeasurementUnderALandingDoesNotWaitForIt(t *testing.T) {
	t.Setenv(quietmachine.TestEnvironment, quietTestMachine)
	for _, held := range []string{"shared", "1"} {
		t.Setenv(quietmachine.HeldEnvironment, held)
		if _, err := Measuring(t.Context(), io.Discard, func() error {
			t.Errorf("measurement ran under %q", held)
			return nil
		}); err == nil {
			t.Errorf("accepted inherited %q for a timed measurement", held)
		}
	}
	t.Setenv(quietmachine.HeldEnvironment, "exclusive")
	checked, err := timed(t.Context(), quietTestMachine, func() []string { return []string{"compile"} }, io.Discard, func() error { return nil })
	if err != nil || !slices.Equal(checked.Competing, []string{"compile"}) {
		t.Errorf("inherited exclusive measurement dropped contention: reading=%+v err=%v", checked, err)
	}
	want := errors.New("measured")
	if reading, err := Measuring(t.Context(), io.Discard, func() error { return want }); !errors.Is(err, want) || reading.Waited != 0 || len(reading.Competing) != 0 {
		t.Fatalf("a measurement under a landing = (%+v, %v), want its own result without waiting and with nothing read of the machine", reading, err)
	}
}

// TestTimedWorkExcludesCompetingWork holds what a timed measurement reads of the machine it runs
// on, beyond the landing it waits for. The process list is given, never the real one, since the
// test's own binary and its go command are in the real one.
//
// Read from a process list, the work that competes is a build tool, a test binary and a go
// command that has no child. A go command that waits on a child is not work, so a server started
// with go run is not, and neither is the measurement's own run, which is its ancestors and what it
// started. A list that cannot be read is reported as what was seen and never as a quiet machine.
//
// A measurement reads the machine as it starts and as it ends. Work seen at either end makes the
// reading contended and is named once, in order. No work seen leaves the reading clean. The wait
// for a landing is returned apart, and is zero on a free machine. The measurement's own failure is
// returned beside the reading.
func TestTimedWorkExcludesCompetingWork(t *testing.T) {
	t.Setenv(quietmachine.HeldEnvironment, "")
	machine, self := quietTestMachine+"-competing", 13
	running := []Process{
		{Name: "systemd", ID: 1, Parent: 0}, {Name: "hyprland", ID: 2, Parent: 1},
		// The measurement's own run: a go command ran the loop, which ran the go command of this process.
		{Name: "go", ID: 10, Parent: 1}, {Name: "loop", ID: 11, Parent: 10}, {Name: "go", ID: 12, Parent: 11}, {Name: "validate", ID: self, Parent: 12},
		// What this process started: a go command that waits on a test binary.
		{Name: "go", ID: 60, Parent: self}, {Name: "recipe.test", ID: 61, Parent: 60},
		// A server started with go run, and an editor's language server.
		{Name: "go", ID: 50, Parent: 1}, {Name: "server", ID: 51, Parent: 50}, {Name: "gopls", ID: 70, Parent: 1},
	}
	// Another session's work: a build's tools under a go command that waits on them, a test binary
	// under another, and a go command with no child yet.
	working := append(slices.Clone(running),
		Process{Name: "go", ID: 20, Parent: 1}, Process{Name: "compile", ID: 21, Parent: 20}, Process{Name: "compile", ID: 23, Parent: 20}, Process{Name: "link", ID: 22, Parent: 20},
		Process{Name: "go", ID: 30, Parent: 1}, Process{Name: "scorecard.test", ID: 31, Parent: 30}, Process{Name: "go", ID: 40, Parent: 1})
	if got := competing(running, self); len(got) != 0 {
		t.Fatalf("with only its own run, a waiting go command and a server beside it the measurement saw %q competing, want none", got)
	}
	busy := []string{"compile", "go", "link", "scorecard.test"}
	if got := competing(working, self); !slices.Equal(got, busy) {
		t.Fatalf("beside another session's build and test the measurement saw %q competing, want %q", got, busy)
	}
	// Seen from the other session's test binary, this process's own test binary competes.
	if got := competing(working, 31); !slices.Contains(got, "recipe.test") || slices.Contains(got, "scorecard.test") {
		t.Fatalf("the other session's test binary saw %q competing, want this run's test binary and not itself", got)
	}
	read := func(listed []Process, err error) func() ([]Process, error) {
		return func() ([]Process, error) { return listed, err }
	}
	if got := seenBeside(read(working, nil), self); !slices.Equal(got, busy) {
		t.Fatalf("a reading of the list gave %q, want %q", got, busy)
	}
	if got := seenBeside(read(nil, errors.New("access denied")), self); len(got) != 1 || !strings.Contains(got[0], "access denied") {
		t.Fatalf("a list that cannot be read gave %q, want the failure named as what was seen", got)
	}

	ctx, measured := t.Context(), errors.New("the measurement's own failure")
	// seen answers each reading of the machine in turn with the next of the lists given.
	seen := func(readings ...[]string) func() []string {
		return func() []string {
			next := readings[0]
			readings = readings[1:]
			return next
		}
	}
	for _, reads := range []struct {
		name         string
		first, last  []string
		want         []string
		failure      error
		wantContends bool
	}{
		{"no work seen", nil, nil, nil, nil, false},
		{"no work seen, and the measurement fails", nil, nil, nil, measured, false},
		{"work seen as it starts", []string{"compile"}, nil, []string{"compile"}, nil, true},
		{"work seen as it ends", nil, []string{"go"}, []string{"go"}, measured, true},
		{"work seen at both ends", []string{"link", "compile"}, []string{"compile", "a.test"}, []string{"a.test", "compile", "link"}, nil, true},
	} {
		var said strings.Builder
		reading, err := timed(ctx, machine, seen(reads.first, reads.last), &said, func() error { return reads.failure })
		if !errors.Is(err, reads.failure) || (err == nil) != (reads.failure == nil) {
			t.Errorf("%s: the measurement returned %v, want its own result %v", reads.name, err, reads.failure)
		}
		if !slices.Equal(reading.Competing, reads.want) || reading.Waited != 0 {
			t.Errorf("%s: the reading is %+v, want %q competing and no wait on a free machine", reads.name, reading, reads.want)
		}
		if strings.Contains(said.String(), "contended") != reads.wantContends {
			t.Errorf("%s: the output says %q, want it to say contended only when work was seen", reads.name, said.String())
		}
	}

	// A landing holds the machine: the measurement waits, runs only once the landing has ended, and
	// returns its wait apart from what it measured.
	held, _, err := quietmachine.Await(ctx, machine, false, noWait)
	testcheck.NoError(t, err)
	var landed, ran atomic.Bool
	written := make(chan struct{})
	output := firstWrite{written: sync.OnceFunc(func() { close(written) })}
	var reading Reading
	var group sync.WaitGroup
	group.Go(func() {
		reading, err = timed(ctx, machine, seen(nil, nil), output, func() error {
			ran.Store(landed.Load())
			return nil
		})
	})
	<-written
	// The wait is read from the clock, which may not have moved since the measurement began to wait.
	for began := time.Now(); time.Since(began) <= 0; {
	}
	landed.Store(true)
	if releaseErr := held(); releaseErr != nil {
		t.Fatal(releaseErr)
	}
	group.Wait()
	if err != nil || !ran.Load() || reading.Waited <= 0 || len(reading.Competing) != 0 {
		t.Fatalf("behind a landing the measurement returned (%+v, %v) and ran after the landing ended: %v; want it to run after, with its wait returned and nothing competing", reading, err, ran.Load())
	}
}

// noticed is a landing's log that closes waiting once the landing says it waits for a timed measurement.
type noticed struct {
	mu      sync.Mutex
	said    strings.Builder
	waiting chan struct{}
	once    sync.Once
}

func (n *noticed) Write(data []byte) (int, error) {
	n.mu.Lock()
	defer n.mu.Unlock()
	n.said.Write(data)
	if strings.Contains(n.said.String(), "waiting for a timed measurement") {
		n.once.Do(func() { close(n.waiting) })
	}
	return len(data), nil
}

// TestMetadataOnlyLandingWhileMeasuring holds a landing beside a timed cell, which holds the quiet machine alone, to
// waiting exactly when it keeps a stage (SQA-774). The landing reads its scope and the stages it keeps before it waits:
// a change to the plan and the findings register that no step's check judges keeps none, so it lands while the cell
// runs; an empty change and an invalid plan are refused at once. A change to the plan alone that names a step keeps
// that step's check, and a change to code keeps every stage: each waits, its check unstarted, until the cell ends.
// Which happens first, the landing's end or its notice of the wait, is read from the two events, never a clock.
func TestMetadataOnlyLandingWhileMeasuring(t *testing.T) {
	t.Parallel()
	machine := quietTestMachine + "-metadata"
	ctx := t.Context()
	measuring, _, err := quietmachine.Await(ctx, machine, true, noWait)
	testcheck.NoError(t, err)
	measured := false
	defer func() {
		if !measured {
			_ = measuring()
		}
	}()
	type ended struct {
		landed string
		err    error
	}
	// start runs a landing beside the cell and gives its end and its log, which says when it starts to wait.
	start := func(ctx context.Context, fixture *repoFixture, reference string) (<-chan ended, *noticed) {
		log := &noticed{waiting: make(chan struct{})}
		done := make(chan ended, 1)
		message := []byte("Change the fixture\n\nCause: the fixture needs a change.\nPredicted effect: first-output holds.\n")
		go func() {
			landed, err := Run(ctx, Options{Repo: fixture.repo, Ref: reference, Message: message, Log: log, Quiet: machine})
			done <- ended{landed, err}
		}()
		return done, log
	}
	// atOnce is how a landing that must not wait ended, refused at once if it waited instead.
	atOnce := func(name string, done <-chan ended, log *noticed) ended {
		t.Helper()
		select {
		case end := <-done:
			return end
		case <-log.waiting:
			t.Fatalf("%s waited for the timed measurement:\n%s", name, log.said.String())
		}
		return ended{}
	}

	metadata := newRowFixture(t, map[string]string{"cmd/x/x.go": "package main\n"})
	metadata.write("cmd/x/x.go", "package main\n\nfunc main() {}\n")
	editPlan(t, metadata, func(document *plan.Plan) { document.Items[0].Steps[0].Rationale = "noted while measuring" })
	metadata.write(findingsRegister, `{"findings":[]}`+"\n")
	done, log := start(ctx, metadata, PlanOnlyRef)
	if end := atOnce("a metadata-only landing", done, log); end.err != nil || end.landed == "" ||
		metadata.git("rev-parse", "HEAD") != end.landed || metadata.read("cmd/x/x.go") != "package main\n\nfunc main() {}\n" {
		t.Fatalf("a metadata-only landing beside a timed cell = (%q, %v), want it landed with the unrelated edit left as it was", end.landed, end.err)
	}

	empty := newRowFixture(t, map[string]string{"cmd/x/x.go": "package main\n"})
	empty.write("cmd/x/x.go", "package main\n\nfunc main() {}\n")
	done, log = start(ctx, empty, PlanOnlyRef)
	if end := atOnce("an empty plan-only landing", done, log); end.err == nil || !strings.Contains(end.err.Error(), "no changes") {
		t.Fatalf("an empty plan-only landing beside a timed cell = %v, want it refused at once for having no changes", end.err)
	}

	invalid := newRowFixture(t, map[string]string{"cmd/x/x.go": "package main\n"})
	invalid.write(plan.Path, "{not valid json\n")
	done, log = start(ctx, invalid, PlanOnlyRef)
	if end := atOnce("an invalid plan-only landing", done, log); end.err == nil || end.landed != "" {
		t.Fatalf("an invalid plan beside a timed cell = (%q, %v), want it refused at once", end.landed, end.err)
	}

	// A change to code keeps every stage, and waits before its first; stopped while it waits, it commits nothing.
	code := newRowFixture(t, map[string]string{"cmd/x/x.go": "package main\n"})
	code.write("cmd/x/x.go", "package main\n\nfunc main() {}\n")
	stopped, stop := context.WithCancel(ctx)
	defer stop()
	head := code.git("rev-parse", "HEAD")
	done, log = start(stopped, code, "row/do")
	select {
	case end := <-done:
		t.Fatalf("a code landing beside a timed cell ended as (%q, %v) without waiting for it", end.landed, end.err)
	case <-log.waiting:
	}
	stop()
	if end := <-done; end.err == nil || end.landed != "" || code.git("rev-parse", "HEAD") != head {
		t.Fatalf("a code landing stopped while it waited = (%q, %v), want it refused with nothing committed", end.landed, end.err)
	}

	// A change to the plan alone that names a step keeps the step's check: it waits, the check unstarted, and lands once
	// the cell ends.
	verified := filepath.Join(t.TempDir(), "verified")
	checked := newCheckedFixture(t, map[string]string{"cmd/x/x.go": "package main\n"}, "touch "+verified)
	editPlan(t, checked, func(document *plan.Plan) { document.Items[0].Steps[0].Rationale = "noted while measuring" })
	done, log = start(ctx, checked, "row/do")
	select {
	case end := <-done:
		t.Fatalf("a plan-only landing that keeps its step's check ended as (%q, %v) beside a timed cell without waiting for it", end.landed, end.err)
	case <-log.waiting:
	}
	if _, err := os.Stat(verified); !errors.Is(err, fs.ErrNotExist) {
		t.Fatalf("the step's check started beside the timed cell (%v)", err)
	}
	measured = true
	testcheck.NoError(t, measuring())
	if end := <-done; end.err != nil || end.landed == "" {
		t.Fatalf("once the cell ended the plan-only landing that keeps its check = (%q, %v), want it landed:\n%s", end.landed, end.err, log.said.String())
	}
	if _, err := os.Stat(verified); err != nil {
		t.Fatalf("the plan-only landing landed without its step's check: %v", err)
	}
}

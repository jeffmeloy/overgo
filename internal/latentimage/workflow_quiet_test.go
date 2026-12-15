package latentimage

import (
	"errors"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"overgo/internal/processcontrol"
	"overgo/internal/quietmachine"
	"overgo/internal/testcheck"
	"overgo/internal/workflowclock"
)

// spoken is an output that says when it is first written to: first closes then.
type spoken struct {
	first chan struct{}
	said  func()
}

// newSpoken is an output not yet written to.
func newSpoken() *spoken {
	first := make(chan struct{})
	return &spoken{first: first, said: sync.OnceFunc(func() { close(first) })}
}

func (s *spoken) Write(line []byte) (int, error) {
	s.said()
	return len(line), nil
}

// TestAWorkflowTimingHoldsTheMachineQuietAlone holds a timing of the workflow to the quiet machine (moss-first-run/quiet):
// while a commit's checks hold the machine shared, the timing waits, says so, and runs nothing; once they let it go, it
// takes the machine alone, then the turns its hold takes, in their order, and times inside them, a shared holder
// refused while it times; it lets the machine go as it ends, and says how long it waited. An exclusive parent
// supplies the machine but the timing still takes its device turn. Two timings of the first run read the text to image section
// at 215.6 s (19c8144b0) and 775.7 s (f3117025d) against 69.4 s, and on 2026-11-21 one waited 4m46s for the card inside
// that section's wall, its turn taken as the session's first context was.
func TestAWorkflowTimingHoldsTheMachineQuietAlone(t *testing.T) {
	// Serial: it clears the mark of a held machine in the process environment, which a commit's checks set for every
	// command they run, this test's binary among them.
	t.Setenv(quietmachine.HeldEnvironment, "")
	ctx := t.Context()
	machine := testcheck.MachineName("workflow-quiet")
	checks, _, err := quietmachine.Await(ctx, machine, false, func() {})
	testcheck.NoError(t, err)
	// taken is written by the timing's goroutine and read once it has ended (done); whether anything was taken before
	// the checks let the machine go is read by the holds against freed, closed as they do, since the machine's lock
	// orders nothing the race detector sees.
	var taken []string
	freed, early := make(chan struct{}), false
	shared := make(chan error, 1)
	hold := func(name string, inner func(work func() error) error) func(work func() error) error {
		return func(work func() error) error {
			select {
			case <-freed:
			default:
				early = true
			}
			taken = append(taken, name)
			return inner(work)
		}
	}
	turns := hold("card", hold("tests", func(work func() error) error { return work() }))
	timing := func() error {
		taken = append(taken, "timing")
		release, err := processcontrol.ShareResource(machine)
		if err == nil {
			err = errors.Join(errors.New("a shared holder was admitted beside the timing"), release())
		} else if errors.Is(err, processcontrol.ErrResourceBusy) {
			err = nil
		}
		shared <- err
		return nil
	}
	output := newSpoken()
	done := make(chan error, 1)
	var waited time.Duration
	go func() {
		var err error
		waited, err = workflowclock.TimedQuietly(ctx, machine, output, turns, timing)
		done <- err
	}()
	select {
	case <-output.first:
	case err := <-done:
		t.Fatalf("the timing ran beside a commit's checks holding the machine shared (%v); want it to wait for them", err)
	}
	close(freed)
	testcheck.NoError(t, checks())
	testcheck.NoError(t, <-done)
	if early {
		t.Fatalf("the timing took %v while it waited for the machine; want nothing taken before the machine", taken)
	}
	if err := <-shared; err != nil {
		t.Errorf("while the timing held the machine, a shared claim: %v; want it refused", err)
	}
	if want := []string{"card", "tests", "timing"}; !slices.Equal(taken, want) {
		t.Errorf("the timing took %v; want the machine, then %v", taken, want)
	}
	// The wait said it began (output.first); its length may read 0 on a clock that steps by half a millisecond.
	t.Logf("the timing waited %v for the commit's checks", waited)
	release := testcheck.Must(processcontrol.HoldResource(machine))(t)
	t.Setenv(quietmachine.HeldEnvironment, "shared")
	taken = nil
	ridden := &strings.Builder{}
	if _, err := workflowclock.TimedQuietly(ctx, machine, ridden, turns, func() error {
		t.Error("workflow timed beside shared work")
		return nil
	}); err == nil || len(taken) != 0 {
		t.Errorf("shared machine: took %v, err=%v", taken, err)
	}
	t.Setenv(quietmachine.HeldEnvironment, "exclusive")
	if _, err := workflowclock.TimedQuietly(ctx, machine, ridden, turns, func() error {
		taken = append(taken, "timing")
		return nil
	}); err != nil || ridden.Len() != 0 || !slices.Equal(taken, []string{"card", "tests", "timing"}) {
		t.Errorf("under an exclusive parent took %v, said %q, err=%v; want the device turns before timing", taken, ridden, err)
	}
	testcheck.NoError(t, release())
}

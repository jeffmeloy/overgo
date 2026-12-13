package main

import (
	"bytes"
	"context"
	"slices"
	"strings"
	"sync"
	"testing"

	"overgo/internal/landing"
	"overgo/internal/overgodbtest"
	"overgo/internal/processcontrol"
	"overgo/internal/quietmachine"
	"overgo/internal/runrecord"
	"overgo/internal/testcheck"
)

// TestALaneStepSharesTheQuietMachineBeforeTheCard holds a run of the cycle's lanes to the quiet machine's order
// (moss-first-run/quiet): each lane's step takes the machine's shared side first, the card's turn inside it for a lane
// on the card, as a commit's checks take them, and its commands are marked held, so a workload its test starts takes no
// side of its own; a run that shares nothing marks nothing. A timing of the workflow holding the machine alone waited
// for the card the audio lane held, while the two evaluate commands the lane's test had started waited for the timing,
// on 2026-11-21: the lane had taken the card and its workloads the machine after it, the timing the machine and then
// the card.
func TestALaneStepSharesTheQuietMachineBeforeTheCard(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	passingPackages(t, root, "card", "host")
	var held []string
	lanes := Plan{
		Suites: []landing.CycleLane{
			{Name: "card", Command: []string{"test", "-count=1"}, Packages: []string{"./card"}, Environment: []string{"OVERGO_CUDA_TEST=1"}},
			{Name: "host", Command: []string{"test", "-count=1"}, Packages: []string{"./host"}},
		},
		HoldsCard: func(request processcontrol.TurnRequest, work func() error) error {
			held = append(held, "card for "+request.Purpose)
			return work()
		},
		SharesMachine: func(purpose string, work func() error) error {
			held = append(held, "machine for "+purpose)
			return work()
		},
	}
	var out bytes.Buffer
	testcheck.NoError(t, executeRun(t.Context(), &out, root, "C:/stores/selected", nil, lanes, scopeLanes))
	if want := []string{"machine for the cycle lane card", "card for the cycle lane card", "machine for the cycle lane host"}; !slices.Equal(held, want) {
		t.Errorf("the lanes' steps took %q; want %q", held, want)
	}
	marked := quietmachine.HeldEnvironment + "=1"
	if environment := stepEnvironment(lanes, []string{"OVERGO_CUDA_TEST=1"}); !slices.Equal(environment, []string{"OVERGO_CUDA_TEST=1", marked}) {
		t.Errorf("a step that shares the machine runs its command under %q; want the lane's environment and %s", environment, marked)
	}
	if environment := stepEnvironment(Plan{}, []string{"OVERGO_CUDA_TEST=1"}); slices.Contains(environment, marked) {
		t.Errorf("a step that shares nothing runs its command under %q; want it unmarked", environment)
	}
}

// timedWaiting holds the machine's turn gate as a timed measurement holds it from the moment it asks for the machine
// alone (quietmachine.Await), so every work that takes the machine's shared side waits until it is let go, while a
// landing's checks that hold that side already, as the gate's do around this test, hold it on; it answers what lets
// the gate go. The gate is named as quietmachine names it.
func timedWaiting(t *testing.T) func() error {
	t.Helper()
	var release func() error
	testcheck.NoError(t, processcontrol.AwaitResource(t.Context(), func() (err error) {
		release, err = processcontrol.HoldResource(quietmachine.Name + "-exclusive")
		return err
	}))
	return release
}

// actOn is the output of a run that takes each needle's act once, as soon as the run has said the needle, and keeps all
// it said.
type actOn struct {
	mu   sync.Mutex
	said strings.Builder
	acts map[string]func()
}

// Write keeps what the run says and takes the act of each needle it has now said, once.
func (output *actOn) Write(said []byte) (int, error) {
	output.mu.Lock()
	defer output.mu.Unlock()
	output.said.Write(said)
	for needle, act := range output.acts {
		if strings.Contains(output.said.String(), needle) {
			delete(output.acts, needle)
			act()
		}
	}
	return len(said), nil
}

// TestQuietLanePlanningAndArmBuildsWait holds the builds and the planning a run starts beside a timed measurement to
// the machine's shared side (SQA-830): with the machine's turn asked for alone, a re-test's planning of its lanes waits
// and says so before it lists a package, and a restoration control's arm builds wait and say so before either arm is
// set up, then build once the ask is let go. A lanes runner's validate and a control's arm built beside Wan's rerun
// 363e5eb0, whose first two trials ran beside a link and a go.
func TestQuietLanePlanningAndArmBuildsWait(t *testing.T) {
	// The run takes the host's machine, as a run started by hand does, not as a landing's command.
	t.Setenv(quietmachine.HeldEnvironment, "")

	t.Run("planning", func(t *testing.T) {
		roots, _ := overgodbtest.DataRoot(t)
		repo, _ := fixtureRepository(t)
		release := timedWaiting(t)
		ctx, stop := context.WithCancelCause(t.Context())
		const waiting = "the lanes' planning: waiting for a timed measurement"
		waits := &actOn{acts: map[string]func(){waiting: func() { stop(context.Canceled) }}}
		err := runArgsIn(ctx, roots, []string{"-run", "-lanes", "-root", repo}, waits)
		testcheck.NoError(t, release())
		// The run has ended, and with it every write of what it said.
		if said := waits.said.String(); err == nil || !strings.Contains(said, waiting) {
			t.Fatalf("a re-test planned beside a timed measurement's ask = %v, having said %q; want it to wait for the measurement, saying so, until its run ended", err, said)
		}
	})

	t.Run("arm builds", func(t *testing.T) {
		fixture, _, _ := runnableRestoration(t, runrecord.LoadStartDropped, 64<<10)
		release := timedWaiting(t)
		ctx, stop := context.WithCancelCause(fixture.ctx)
		var once sync.Once
		var released error
		let := func() { once.Do(func() { released = release() }) }
		const waiting = "the control arm's build: waiting for a timed measurement"
		waits := &actOn{acts: map[string]func(){
			waiting: let,
			// The arms set up, the run ends before its trials; and a run whose builds did not wait meets the ask at its first
			// trial, and ends there.
			"the candidate arm at": func() { stop(context.Canceled) },
			"measuring: waiting":   func() { stop(context.Canceled) },
		}}
		err := runArgsIn(ctx, fixture.roots, []string{"-root", fixture.repo, "-restoration-controls", "run", "-keys", fixture.keys["resident"], fixture.pinned}, waits)
		let()
		testcheck.NoError(t, released)
		said := waits.said.String()
		if waited, built := strings.Index(said, waiting), strings.Index(said, "the control arm at"); err == nil || waited < 0 || built < waited ||
			strings.Count(said, "and built") != 2 {
			t.Fatalf("a control whose arms built beside a timed measurement's ask = %v, having said %q; want its first build to wait, saying so, and both arms to build once the ask was let go",
				err, said)
		}
	})
}

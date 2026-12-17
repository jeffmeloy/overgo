// Package quietmachine keeps a timed measurement off a busy machine. It holds
// the one host-wide resource whose two sides do that, the wait for a side,
// and the entry overgo's own workloads take the shared side by.
//
// The package is its own, and small, so that the commands that train,
// evaluate and serve a recipe can take a side without importing the commit
// checks, and so that no package a capability is identified by imports it:
// a change here moves no capability's identity and expires no answer.
package quietmachine

import (
	"context"
	"errors"
	"fmt"
	"io"
	"os"
	"time"

	"overgo/internal/envsetting"
	"overgo/internal/processcontrol"
)

// Name names the host-wide resource. A commit's checks hold it shared for as
// long as they run, and so does each of overgo's own workloads while it works
// (Workload). A timed measurement holds it alone while it measures, so what
// it reads is the model's time and not a compile's or a training run's. Each
// side waits for the other's holders, and for no longer than they hold it.
const Name = "overgo-quiet-machine"

// TestEnvironment selects the private resource a test shares with its child commands.
const TestEnvironment = "OVERGO_TEST_QUIET_MACHINE"

// Current names the machine for this workload and its status readers.
func Current() string {
	if name := envsetting.UncachedNeutral(TestEnvironment, "isolate a test's process locks from timed work"); name != "" {
		return name
	}
	return Name
}

// ExclusiveGate names the turn gate a timed measurement holds while draining shared work.
func ExclusiveGate(machine string) string { return machine + "-exclusive" }

// HeldEnvironment names the machine access a parent holds for a child.
const HeldEnvironment = "OVERGO_QUIET_MACHINE_HELD"

// HeldShared marks a workload that can run beside other workloads.
const HeldShared = "shared"

// HeldExclusive marks a timed run with the machine to itself.
const HeldExclusive = "exclusive"

// WorkflowRecord names a workflow timing file whose writer needs an exclusive turn.
const WorkflowRecord = "OVERGO_WORKFLOW_RECORD"

// Exclusive takes the machine for timing or uses an exclusive parent's hold.
// Waiting for a shared parent would deadlock. The old "1" cannot prove isolation.
func Exclusive(ctx context.Context, machine string, waiting func()) (func() error, time.Duration, error) {
	switch held := os.Getenv(HeldEnvironment); held {
	case "":
		return Await(ctx, machine, true, waiting)
	case HeldExclusive:
		return func() error { return nil }, 0, nil
	default:
		return nil, 0, fmt.Errorf("timing requires exclusive access to the quiet machine, inherited %q; run outside the shared workload", held)
	}
}

// Status reports whether the quiet machine named is currently held by another
// process without waiting: empty when free, "shared (...)" when held shared by
// commit checks or workloads, or "exclusive (...)" when held alone by a timed
// measurement or recording.
func Status(name string) string {
	release, err := processcontrol.HoldResource(name)
	if err == nil {
		_ = release()
		return ""
	}
	if !errors.Is(err, processcontrol.ErrResourceBusy) {
		return ""
	}
	shared, shareErr := processcontrol.ShareResource(name)
	if shareErr == nil {
		_ = shared()
		return "shared (commit check or workload active)"
	}
	if errors.Is(shareErr, processcontrol.ErrResourceBusy) {
		return "exclusive (timed measurement or recording active)"
	}
	return ""
}

// Await takes one side of the quiet machine named, waiting for the other
// side's holders to release it: alone for a timed measurement, shared for a
// commit's checks or a workload. An exclusive waiter holds a turn gate
// (name+"-exclusive") while draining active shared holders so continuous
// shared workloads cannot starve a timed measurement; both sides take the gate
// before name so no deadlock is possible. It calls waiting once, when the
// machine is found busy, and returns how long the wait took, zero when free.
func Await(ctx context.Context, name string, alone bool, waiting func()) (release func() error, waited time.Duration, err error) {
	started, announced := time.Now(), false
	gate := ExclusiveGate(name)
	take := func(claim func() (func() error, error)) (func() error, error) {
		var held func() error
		err := processcontrol.AwaitResource(ctx, func() error {
			var claimed error
			held, claimed = claim()
			if errors.Is(claimed, processcontrol.ErrResourceBusy) && !announced {
				announced = true
				waiting()
			}
			return claimed
		})
		return held, err
	}
	if alone {
		releaseGate, err := take(func() (func() error, error) { return processcontrol.HoldResource(gate) })
		if err != nil {
			return nil, 0, err
		}
		hold, err := take(func() (func() error, error) { return processcontrol.HoldResource(name) })
		if err != nil {
			return nil, 0, errors.Join(err, releaseGate())
		}
		release = func() error { return errors.Join(hold(), releaseGate()) }
	} else {
		release, err = take(func() (func() error, error) {
			releaseGate, claimed := processcontrol.ShareResource(gate)
			if claimed != nil {
				return nil, claimed
			}
			hold, claimed := processcontrol.ShareResource(name)
			releaseErr := releaseGate()
			if claimed != nil {
				return nil, claimed
			}
			return hold, releaseErr
		})
		if err != nil {
			return nil, 0, err
		}
	}
	// The holder may release just as the waiter cancels, after AwaitResource
	// checked the context but before the final claim succeeded.
	if ended := context.Cause(ctx); ended != nil {
		return nil, 0, errors.Join(ended, release())
	}
	if announced {
		waited = time.Since(started)
	}
	return release, waited, nil
}

// Workload returns work as one of overgo's own workloads runs it: on the
// shared side of the quiet machine, so a timed measurement and the work are
// never beside one another. The command named waits for a timed measurement
// in progress and says so on output, and a timed measurement waits for the
// work to end. A command whose holder has the machine for it takes no side
// (HeldEnvironment), and neither does one on a system that has no holds.
func Workload(name string, output io.Writer, work func() error) func() error {
	return func() error { return Run(context.Background(), name, output, work) }
}

// Run shares the machine for work unless the caller already holds it. Cancellation
// while waiting returns the caller's cause without starting work.
func Run(ctx context.Context, name string, output io.Writer, work func() error) error {
	return sharing(ctx, Current(), name, output, work)
}

// sharing is Workload's run on the machine named.
func sharing(ctx context.Context, machine, name string, output io.Writer, work func() error) (err error) {
	if os.Getenv(HeldEnvironment) != "" {
		return work()
	}
	release, waited, err := Await(ctx, machine, false, func() {
		fmt.Fprintf(output, "%s: waiting for a timed measurement on this machine to finish\n", name)
	})
	if err != nil {
		return fmt.Errorf("the quiet machine: %w", err)
	}
	defer func() { err = errors.Join(err, release()) }()
	if waited > 0 {
		fmt.Fprintf(output, "%s: waited %s for a timed measurement on this machine\n", name, waited.Round(time.Millisecond))
	}
	return work()
}

package device

import (
	"errors"
	"sync"
	"testing"

	"overgo/internal/testcheck"
)

func TestWorkerCloseMemoizesShutdownError(t *testing.T) {
	want := errors.New("shutdown failed")
	worker := &Worker{
		stop: make(chan chan error),
		done: make(chan struct{}),
	}
	worker.close = sync.OnceValue(worker.stopAndWait)
	go func() {
		result := <-worker.stop
		result <- want
	}()

	if got := worker.Close(); !errors.Is(got, want) {
		t.Fatalf("first Close() error = %v, want %v", got, want)
	}
	if got := worker.Close(); !errors.Is(got, want) {
		t.Fatalf("second Close() error = %v, want memoized %v", got, want)
	}
}

// TestWorkerHandoffCost checks spinning requests reuse storage without sharing their results.
func TestWorkerHandoffCost(t *testing.T) {
	worker := testcheck.Must(Start(func() (*State, error) { return &State{}, nil }, func(*State) error { return nil }))(t)
	defer func() { testcheck.NoError(t, worker.Close()) }()
	ctx := t.Context()
	testcheck.NoError(t, worker.Spin(ctx, true))
	nothing := func(*State) error { return nil }
	allocations := testing.AllocsPerRun(5, func() {
		testcheck.NoError(t, worker.Do(ctx, nothing))
	})
	if allocations != 0 {
		t.Errorf("a spinning handoff allocates %g objects, want zero", allocations)
	}
	var calls sync.WaitGroup
	for _, want := range []error{nil, errors.New("first caller"), errors.New("second caller")} {
		calls.Go(func() {
			if got := worker.Do(ctx, func(*State) error { return want }); got != want {
				t.Errorf("handoff returned %v, want %v", got, want)
			}
		})
	}
	calls.Wait()
	testcheck.NoError(t, worker.Spin(ctx, false))
	testcheck.NoError(t, worker.Do(ctx, nothing))
}

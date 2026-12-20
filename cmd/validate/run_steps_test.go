package main

import (
	"testing"

	"overgo/internal/testcheck"
)

// TestAStepThatEndsTheStepsHoldsNothingMore holds runSteps to ending at a step that answers errNoMoreSteps (SQA-438):
// of three steps whose second ends them, two run inside outer and the third neither runs nor has outer take what it
// holds, the end no failure. A run of the lanes that yielded had taken the card's turn for each step after its yield,
// to run nothing.
func TestAStepThatEndsTheStepsHoldsNothingMore(t *testing.T) {
	t.Parallel()
	held, ran := 0, 0
	steps := []func() error{
		func() error { ran++; return nil },
		func() error { ran++; return errNoMoreSteps },
		func() error { ran++; return nil },
	}
	next := -1
	testcheck.NoError(t, runSteps(func(work func() error) error { held++; return work() },
		func() bool { next++; return next < len(steps) }, func() error { return steps[next]() }))
	if held != 2 || ran != 2 {
		t.Errorf("three steps whose second ends them were held %d times and ran %d; want two of each", held, ran)
	}
}

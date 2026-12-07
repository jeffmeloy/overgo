package landing

import (
	"testing"

	"overgo/internal/testcheck"
)

// TestAStepThatEndsTheStepsTakesNoMoreTurns holds holdTurnEach to ending at a step that answers ErrNoMoreSteps
// (SQA-438): of three steps whose second ends them, two take their turns and the third takes none and does not run,
// the end no failure. A run of the lanes that yielded had taken the card's turn and the test turn for each step after
// its yield, to run nothing.
func TestAStepThatEndsTheStepsTakesNoMoreTurns(t *testing.T) {
	// Serial: overrides testTurn so the fixture never contends on the live machine-wide test turn.
	turn := testTurn
	testTurn = func() string { return "overgo-test-no-more-steps" }
	t.Cleanup(func() { testTurn = turn })
	turns, ran := 0, 0
	steps := []func() error{
		func() error { ran++; return nil },
		func() error { ran++; return ErrNoMoreSteps },
		func() error { ran++; return nil },
	}
	testcheck.NoError(t, holdTurnEach(testTurn(), "a fixture lane", func(work func() error) error { turns++; return work() }, steps))
	if turns != 2 || ran != 2 {
		t.Errorf("three steps whose second ends them took %d turns and ran %d; want two of each", turns, ran)
	}
}

// TestARerunThatPassesContinuesTheRemainingSteps holds holdTurnEach to SQA-621:
// when outer reruns a step (as ShareLaneTurn does on a card memory refusal) and the
// first attempt returned ErrNoMoreSteps while the rerun returns nil, the rerun is the
// step's answer and the remaining steps still run.
func TestARerunThatPassesContinuesTheRemainingSteps(t *testing.T) {
	// Serial: overrides testTurn so the fixture never contends on the live machine-wide test turn.
	turn := testTurn
	testTurn = func() string { return "overgo-test-no-more-steps" }
	t.Cleanup(func() { testTurn = turn })
	attempts, ran := 0, 0
	steps := []func() error{
		func() error { ran++; return nil },
		func() error {
			ran++
			attempts++
			if attempts == 1 {
				return ErrNoMoreSteps
			}
			return nil
		},
		func() error { ran++; return nil },
	}
	outer := func(work func() error) error {
		if err := work(); err != nil {
			return err
		}
		if attempts == 1 {
			return work()
		}
		return nil
	}
	testcheck.NoError(t, holdTurnEach(testTurn(), "a fixture lane", outer, steps))
	if attempts != 2 || ran != 4 {
		t.Fatalf("attempts=%d ran=%d; want step 2 rerun once and step 3 executed (attempts=2, ran=4)", attempts, ran)
	}
}

package landing

import (
	"errors"
	"strings"
	"testing"

	"overgo/internal/processcontrol"
	"overgo/internal/testcheck"
)

// TestCardLanesShareTheCard holds the tests of a lane on the card, which the re-test runs (ShareLaneTurn), to sharing
// it dynamically with no manual mark (SQA-548). Work that passes runs once, work that fails with no refusal runs once
// and its failure is its answer, and work one of whose processes was refused memory that other runs held runs again
// with the whole card, the second run its answer, since the refusal says nothing of what the work checks.
func TestCardLanesShareTheCard(t *testing.T) {
	// Serial: it names the lane turn the tests take, not the host's own, and the environment the turn is passed in.
	const name = processcontrol.CardTurnPrefix + "test-lanes-share"
	turn := laneTurn
	laneTurn = func() (string, error) { return name, nil }
	t.Cleanup(func() { laneTurn = turn })
	failure := errors.New("the work failed")
	// ran runs a lane's work whose first run fails, a process of it refused memory where refused says so, and answers
	// how many times the work ran and how it ended.
	ran := func(refused bool) (int, error) {
		runs := 0
		err := ShareLaneTurn("a lane of the test", func() error {
			if !strings.Contains(uncachedHeldTurns(), name) {
				t.Errorf("the work's processes start in %q, want them to ride the lane's place on %s", uncachedHeldTurns(), name)
			}
			if runs++; runs > 1 {
				return nil
			}
			if refused {
				processcontrol.NoteCardRefusal(name)
			}
			return failure
		})
		return runs, err
	}
	if runs, err := ran(false); runs != 1 || !errors.Is(err, failure) {
		t.Fatalf("work that failed with no refusal ran %d times and ended with %v, want once and its own failure", runs, err)
	}
	if runs, err := ran(true); runs != 2 || err != nil {
		t.Fatalf("work refused memory under its share ran %d times and ended with %v, want a second run with the whole card as its answer", runs, err)
	}
	// Passing work never reruns with the whole card even if a subtest exercised and noted a card refusal (SQA-626).
	passedRuns := 0
	testcheck.NoError(t, ShareLaneTurn("a lane of the test", func() error {
		passedRuns++
		processcontrol.NoteCardRefusal(name)
		return nil
	}))
	if passedRuns != 1 {
		t.Fatalf("passing work that noted a card refusal ran %d times, want 1", passedRuns)
	}

}

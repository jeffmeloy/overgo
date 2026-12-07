package main

import (
	"errors"
	"testing"

	"overgo/internal/plan"
)

// TestAPublishedScorecardFilesItsGaps verifies that a scorecard is published only by a run the loop started, which
// files its gaps as rows: a publication by hand is refused before anything is read, naming the loop's command, and
// one the loop started, or a scorecard only printed, goes on.
func TestAPublishedScorecardFilesItsGaps(t *testing.T) {
	t.Setenv(plan.PublishedByTheLoopEnvironment, "")
	if err := refuseHandPublication(publishing([]string{"-scorecard", "-publish"})); !errors.Is(err, errHandPublication) {
		t.Fatalf("a publication outside the loop returned %v, want it refused", err)
	}
	for _, args := range [][]string{{"-scorecard"}, {"-scorecard", "-publish=false"}} {
		if err := refuseHandPublication(publishing(args)); err != nil {
			t.Fatalf("%q, which publishes nothing, was refused: %v", args, err)
		}
	}
	t.Setenv(plan.PublishedByTheLoopEnvironment, "1")
	if err := refuseHandPublication(publishing([]string{"-scorecard", "-publish"})); err != nil {
		t.Fatalf("a publication the loop started was refused: %v", err)
	}
}

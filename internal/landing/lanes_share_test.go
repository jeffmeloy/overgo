package landing

import (
	"bytes"
	"errors"
	"os"
	"strconv"
	"strings"
	"testing"

	"overgo/internal/processcontrol"
	"overgo/internal/testcheck"
)

// TestACommitsCardLanesShareTheCard holds the tests of a lane on the card to sharing it dynamically with no manual
// mark, and timed work to keeping it alone (SQA-548). Work that passes runs once, work that fails with no refusal runs
// once and its failure is its answer, and work one of whose processes was refused memory that other runs held runs
// again with the whole card, the second run its answer, since the refusal says nothing of what the work checks. A
// commit holds a share for its lanes, runs a lane again with the whole card where one of its processes was refused,
// and takes the whole card for the stage after, the benchmark's, which is timed; once it holds the whole card it keeps it.
func TestACommitsCardLanesShareTheCard(t *testing.T) {
	// Serial: it names the lane turn the tests take, not the host's own, and the environment the turn is passed in.
	name := processcontrol.CardTurnPrefix + "test-lanes-share-" + strconv.Itoa(os.Getpid())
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

	// A commit: a share for its lanes, the whole card for a lane refused under it and for the stage after.
	var said bytes.Buffer
	l := &landing{Options: Options{Log: &said, Ref: "row/step"}}
	testcheck.NoError(t, l.takeCard(t.Context(), true))
	if !l.cardShared {
		t.Fatal("a commit's lanes hold the whole card instead of taking a dynamic share")
	}
	passedRuns = 0
	if out, err := l.againAlone(t.Context(), "device", func() (string, error) {
		passedRuns++
		processcontrol.NoteCardRefusal(name)
		return "passed", nil
	}); passedRuns != 1 || err != nil || out != "passed" || !l.cardShared {
		t.Fatalf("passing lane that noted a card refusal ran %d times (out=%q err=%v shared=%v), want 1 and still shared", passedRuns, out, err, l.cardShared)
	}
	runs := 0
	output, err := l.againAlone(t.Context(), "device", func() (string, error) {
		if runs++; runs > 1 {
			return "passed", nil
		}
		processcontrol.NoteCardRefusal(name)
		return "", failure
	})
	if runs != 2 || err != nil || output != "passed" || l.cardShared || !strings.Contains(said.String(), "lane device was refused memory of the card that other runs held") {
		t.Fatalf("a lane refused memory under the commit's share ran %d times and ended with %q, %v, the card shared %v, the commit saying %q; want a second run with the whole card", runs, output, err, l.cardShared, said.String())
	}
	runs = 0
	if _, err := l.againAlone(t.Context(), "device", func() (string, error) { runs++; return "", failure }); runs != 1 || !errors.Is(err, failure) {
		t.Fatalf("a lane that failed with the whole card ran %d times and ended with %v, want once and its own failure", runs, err)
	}
	testcheck.NoError(t, l.takeCard(t.Context(), true))
	if l.cardShared {
		t.Fatal("a commit that held the whole card gave it up for a share")
	}
	testcheck.NoError(t, l.card())

	timed := &landing{Options: Options{Log: &said, Ref: "row/step"}}
	testcheck.NoError(t, timed.takeCard(t.Context(), true))
	testcheck.NoError(t, timed.holdCard(t.Context()))
	if timed.cardShared {
		t.Fatal("a commit's timed stage runs on the share its lanes held, want the whole card")
	}
	testcheck.NoError(t, timed.card())
}

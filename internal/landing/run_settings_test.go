package landing

import (
	"errors"
	"slices"
	"strings"
	"sync"
	"testing"

	"overgo/internal/processcontrol"
	"overgo/internal/testcheck"
)

// TestTwoRunsAtOnceKeepTheirOwnSettings holds the lanes a run lists and the card's turn it takes to the run's own: two
// runs at once, each under a context naming its own lane table and turn, hold their turns at the same time, and each
// lists its own lanes, builds a test file where its own lanes build and not where the other's do, and names its own
// turn, held, to the processes it starts. The table and the turn had been package variables a test replaced, so every
// test that named either ran alone (SQA-758).
func TestTwoRunsAtOnceKeepTheirOwnSettings(t *testing.T) {
	t.Parallel()
	names := []string{"first", "second"}
	type seen struct {
		lanes               []string
		builds, othersBuild bool
		held                bool
	}
	saw, ended := make([]seen, len(names)), make([]error, len(names))
	// inside counts the runs that hold their turn, or have ended without: each run reads what it sees once both hold
	// theirs, so the two runs' turns are held at once.
	var inside sync.WaitGroup
	inside.Add(len(names))
	var runs sync.WaitGroup
	for index, name := range names {
		turn := processcontrol.CardTurnPrefix + testcheck.MachineName("settings-"+name)
		ctx := withLanes(atLaneTurn(t.Context(), turn), []lane{{name: name, tags: name, packages: []string{"./internal/" + name}}})
		entered := sync.OnceFunc(inside.Done)
		runs.Go(func() {
			defer entered()
			ended[index] = ShareLaneTurn(ctx, processcontrol.TurnRequest{Purpose: "the " + name + " run"}, func() error {
				entered()
				inside.Wait()
				other := names[len(names)-1-index]
				builds, err := runsInALane(ctx, "internal/"+name+"/lane_test.go", []byte("//go:build "+name+"\n\npackage "+name+"\n"))
				othersBuild, otherErr := runsInALane(ctx, "internal/"+other+"/lane_test.go", []byte("//go:build "+other+"\n\npackage "+other+"\n"))
				saw[index] = seen{lanes: RetestLaneNames(ctx), builds: builds, othersBuild: othersBuild, held: strings.Contains(uncachedHeldTurns(), turn)}
				return errors.Join(err, otherErr)
			})
		})
	}
	runs.Wait()
	for index, name := range names {
		if ended[index] != nil {
			t.Fatalf("the %s run ended %v", name, ended[index])
		}
		if got := saw[index]; !slices.Equal(got.lanes, []string{name}) || !got.builds || got.othersBuild || !got.held {
			t.Errorf("the %s run listed lanes %v, built its own lane's file %t and the other's %t, and named its turn held %t; "+
				"want its own lane, its own file built and not the other's, and its turn held", name, got.lanes, got.builds, got.othersBuild, got.held)
		}
	}
}

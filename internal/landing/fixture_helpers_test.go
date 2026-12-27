package landing

import (
	"bufio"
	"context"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"os"
	"os/exec"
	"path/filepath"
	"testing"

	"overgo/internal/gosyntax"
	"overgo/internal/processcontrol"
	"overgo/internal/testcheck"
)

// laneTurnHolderEnvironment carries the lane turn's name to a process of this test binary that holds it
// (TestLaneTurnHolder).
const laneTurnHolderEnvironment = "OVERGO_TEST_LANE_TURN_HOLDER"

// TestLaneTurnHolder is a process of heldTurn: it holds the turn its environment names, says any wait for it and that
// it holds it, and gives it up when its parent closes its input. It passes at once in any other run.
func TestLaneTurnHolder(t *testing.T) {
	// Serial: the holder process uses its standard streams to coordinate with its parent.
	name := os.Getenv(laneTurnHolderEnvironment)
	if name == "" {
		return
	}
	release := testcheck.Must(processcontrol.TakeTurn(name, "a lane turn's holder", os.Stdout))(t)
	fmt.Println("taken")
	_, err := io.Copy(io.Discard, os.Stdin)
	testcheck.NoError(t, errors.Join(err, release()))
}

// heldTurn holds the lane turn of the run under ctx (laneTurn) for a test's goroutine, from a process of its own as a
// run holds it (holdTurnNamed). A turn held in the test's own process was ridden by the landing it ran, which then went
// on without waiting, so the commit a test made "during the wait" raced it.
func heldTurn(t *testing.T, ctx context.Context, held, let chan struct{}) func() {
	return func() {
		name, err := laneTurn(ctx)
		if err != nil {
			t.Error(err)
			close(held)
			return
		}
		holdTurnNamed(t, name, held, let)
	}
}

// withLanes is ctx with the landings and re-tests run under it taking table, a test's fixture's, in place of the host's
// lanes (lanesIn), so landings over different fixtures run at once.
func withLanes(ctx context.Context, table []lane) context.Context {
	return context.WithValue(ctx, laneTableKey{}, table)
}

// atLaneTurn is ctx with the landings and lanes run under it taking the turn named in place of the card's own
// (laneTurn), so a test holds and waits on a turn of its own beside the other tests and any run on the card.
func atLaneTurn(ctx context.Context, name string) context.Context {
	return context.WithValue(ctx, laneTurnKey{}, name)
}

// holdTurnNamed holds the turn named from a process of this test binary (TestLaneTurnHolder): it closes held once the
// turn is the holder's and keeps it until let closes.
func holdTurnNamed(t *testing.T, name string, held, let chan struct{}) {
	holder := exec.Command(os.Args[0], "-test.run=^TestLaneTurnHolder$")
	holder.Env = append(os.Environ(), laneTurnHolderEnvironment+"="+name)
	input := testcheck.Must(holder.StdinPipe())(t)
	output := testcheck.Must(holder.StdoutPipe())(t)
	if err := holder.Start(); err != nil {
		t.Error(err)
		close(held)
		return
	}
	lines := bufio.NewScanner(output)
	for lines.Scan() && lines.Text() != "taken" {
	}
	close(held)
	<-let
	if err := errors.Join(input.Close(), holder.Wait()); err != nil {
		t.Error(err)
	}
}

// heldFile is what the checkout holds at the slash path name, or nothing where it holds no such file.
func heldFile(checkout *repoFixture, name string) string {
	data, err := os.ReadFile(filepath.Join(checkout.repo, filepath.FromSlash(name)))
	if !errors.Is(err, fs.ErrNotExist) {
		testcheck.NoError(checkout.t, err)
	}
	return string(data)
}

// packageSnapshot is a syntax snapshot of one package file, internal/p/p.go, holding source.
func packageSnapshot(t *testing.T, source string) gosyntax.Snapshot {
	t.Helper()
	result := testcheck.Must((gosyntax.Snapshot{}).Overlay(map[string][]byte{"internal/p/p.go": []byte(source)}))(t)
	return result
}

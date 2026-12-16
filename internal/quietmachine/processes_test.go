package quietmachine

import (
	"errors"
	"slices"
	"strings"
	"testing"

	"overgo/internal/processcontrol"
)

// TestWorkBesideExcludesTheMeasurementTree covers waiting commands, unrelated
// builds, tests, descendants and a failed reading of the process list.
func TestWorkBesideExcludesTheMeasurementTree(t *testing.T) {
	t.Parallel()
	const self = 13
	running := []processcontrol.Process{
		{Name: "systemd", ID: 1, Parent: 0}, {Name: "hyprland", ID: 2, Parent: 1},
		// The measurement's own run: a go command ran the loop, which ran the go command of this process.
		{Name: "go", ID: 10, Parent: 1}, {Name: "loop", ID: 11, Parent: 10}, {Name: "go", ID: 12, Parent: 11}, {Name: "validate", ID: self, Parent: 12},
		// What this process started: a go command that waits on a test binary.
		{Name: "go", ID: 60, Parent: self}, {Name: "recipe.test", ID: 61, Parent: 60},
		// A server started with go run, and an editor's language server.
		{Name: "go", ID: 50, Parent: 1}, {Name: "server", ID: 51, Parent: 50}, {Name: "gopls", ID: 70, Parent: 1},
	}
	// Another session's work: a build's tools under a go command that waits on them, a test binary
	// under another, and a go command with no child yet.
	working := append(slices.Clone(running),
		processcontrol.Process{Name: "go", ID: 20, Parent: 1}, processcontrol.Process{Name: "compile", ID: 21, Parent: 20}, processcontrol.Process{Name: "compile", ID: 23, Parent: 20}, processcontrol.Process{Name: "link", ID: 22, Parent: 20},
		processcontrol.Process{Name: "go", ID: 30, Parent: 1}, processcontrol.Process{Name: "scorecard.test", ID: 31, Parent: 30}, processcontrol.Process{Name: "go", ID: 40, Parent: 1})
	if got := competing(running, self); len(got) != 0 {
		t.Fatalf("with only its own run, a waiting go command and a server beside it the measurement saw %q competing, want none", got)
	}
	busy := []string{"compile", "go", "link", "scorecard.test"}
	if got := competing(working, self); !slices.Equal(got, busy) {
		t.Fatalf("beside another session's build and test the measurement saw %q competing, want %q", got, busy)
	}
	// Seen from the other session's test binary, this process's own test binary competes.
	if got := competing(working, 31); !slices.Contains(got, "recipe.test") || slices.Contains(got, "scorecard.test") {
		t.Fatalf("the other session's test binary saw %q competing, want this run's test binary and not itself", got)
	}
	read := func(listed []processcontrol.Process, err error) func() ([]processcontrol.Process, error) {
		return func() ([]processcontrol.Process, error) { return listed, err }
	}
	if got := seenBeside(read(working, nil), self); !slices.Equal(got, busy) {
		t.Fatalf("a reading of the list gave %q, want %q", got, busy)
	}
	if got := seenBeside(read(nil, errors.New("access denied")), self); len(got) != 1 || !strings.Contains(got[0], "access denied") {
		t.Fatalf("a list that cannot be read gave %q, want the failure named as what was seen", got)
	}
}

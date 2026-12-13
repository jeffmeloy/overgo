package processcontrol

import (
	"fmt"
	"slices"
	"strings"
	"testing"

	"overgo/internal/envsetting"
	"overgo/internal/testcheck"
)

// TestAProcessThatOutlivesItsStarterRidesNothingItHolds holds a detached process's environment to nothing that says
// its starter holds a turn or the quiet machine for it (SQA-682): the turns held and the quiet machine's hold go, given
// or inherited, and every other setting stays; and a turn named to this process whose holder holds it no more is no
// turn this process holds, so work no one waits on still yields to a commit attempt. Three generations of re-test
// runners had ridden a commit attempt's turn from a process 14 hours dead, and none yielded.
func TestAProcessThatOutlivesItsStarterRidesNothingItHolds(t *testing.T) {
	held := []string{envsetting.TurnEnvironment + `={"overgo-commit-attempt:1:2":2}`, "OVERGO_QUIET_MACHINE_HELD=1"}
	given := append([]string{"PATH=/bin", "OVERGO_BACKGROUND=" + AttemptTurnPrefix}, held...)
	if got := detachedEnvironment(given); !slices.Equal(got, []string{"PATH=/bin", "OVERGO_BACKGROUND=" + AttemptTurnPrefix}) {
		t.Fatalf("a detached process is given %q; want every setting but what its starter holds", got)
	}
	testcheck.SetenvUnlogged(t, envsetting.TurnEnvironment, fmt.Sprintf(`{"overgo-test-turn-gone":%d}`, 1<<30))
	t.Setenv("OVERGO_QUIET_MACHINE_HELD", "1")
	for _, setting := range detachedEnvironment(nil) {
		if strings.HasPrefix(setting, envsetting.TurnEnvironment+"=") || strings.HasPrefix(setting, "OVERGO_QUIET_MACHINE_HELD=") {
			t.Fatalf("a detached process inherits %q from its starter", setting)
		}
	}
	if testcheck.Must(holdsAnyTurn())(t) {
		t.Fatal("a turn named by a holder that holds it no more reads as held; want none, so the process yields to a commit attempt")
	}
}

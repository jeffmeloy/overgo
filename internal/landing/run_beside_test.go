package landing

import (
	"testing"

	"overgo/internal/processcontrol"
	"overgo/internal/testcheck"
)

// TestALandingBesideARunWaitsOnlyForTheDevice exercises the real landing
// while another process holds the card. It must retain its machine share
// while queued and release it even if the checkout moved during the wait.
func TestALandingBesideARunWaitsOnlyForTheDevice(t *testing.T) {
	t.Parallel()
	turn := testcheck.MachineName("lane-turn")
	_, _, _, err := landBesideACommit(t, turn)
	if err == nil {
		t.Fatal("the landing published on a moved trunk")
	}
	release := testcheck.Must(processcontrol.HoldResource(turn + "-machine"))(t)
	testcheck.NoError(t, release())
}

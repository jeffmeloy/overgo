package schulz

import "testing"

// Changing this schedule changes the meaning of existing Muon checkpoints.
func TestMuonSchedule(t *testing.T) {
	t.Parallel()
	if Stage1Iterations != 8 || Stage2Iterations != 2 || FrobeniusGuard != 1e-12 {
		t.Fatal("changed the fixed Muon iteration schedule or norm guard")
	}
}

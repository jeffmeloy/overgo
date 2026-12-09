package overgodbtest

import "testing"

// TestLiveStoreIsTheSmokeReferenceElseLocal holds the one live-store helper to the read-only reference store the smoke
// lane names, and to the live root's own store where it names none (SQA-701).
func TestLiveStoreIsTheSmokeReferenceElseLocal(t *testing.T) {
	t.Setenv("OVERGO_SMOKE_REFERENCE_STORE", "")
	if got := LiveStore("local"); got != "local" {
		t.Fatalf("with no reference store named, the live store is %q; want the local one", got)
	}
	t.Setenv("OVERGO_SMOKE_REFERENCE_STORE", "reference")
	if got := LiveStore("local"); got != "reference" {
		t.Fatalf("with a reference store named, the live store is %q; want it", got)
	}
}

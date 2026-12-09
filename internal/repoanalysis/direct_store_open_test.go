package repoanalysis

import "testing"

// TestAStoreOpenedFromTheDataRootIsALiveStoreRead holds the live-store rule to every way a test reads the live store
// (SQA-701): through overgodbtest's helper, and by resolving the data root and opening its store directly, which 27 test
// files did and passed the rule, measurement pins among them; a test that resolves the root and opens a store of its
// own, or opens none, reads no live store.
func TestAStoreOpenedFromTheDataRootIsALiveStoreRead(t *testing.T) {
	t.Parallel()
	for source, want := range map[string]bool{
		"store := overgodbtest." + "LiveStore(t)":                                                              true,
		"roots, err := dataroot." + "Resolve()\nstore, err := overgodb." + "OpenReadOnly(roots.Store)":         true,
		"roots := testcheck.Must(dataroot." + "Resolve())(t)\nstore := overgodbtest." + "Open(t, roots.Store)": true,
		"roots, err := dataroot." + "Resolve()\nstore := overgodbtest." + "Open(t, t.TempDir())":               false,
		"roots, err := dataroot." + "Resolve()\nmodel := roots.ResolveModelPath(\"x\")":                        false,
	} {
		if got := readsLiveStore(source); got != want {
			t.Errorf("readsLiveStore(%q) = %t, want %t", source, got, want)
		}
	}
}

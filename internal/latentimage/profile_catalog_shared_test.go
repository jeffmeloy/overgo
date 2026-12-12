package latentimage

import (
	"path/filepath"
	"reflect"
	"testing"

	"overgo/internal/testcheck"
)

// TestResolvingAProfileLeavesTheSharedCatalogAsDecoded holds a resolution to writing a model's scheduler shifts into a
// policy of its own: the catalog is decoded once and shared by every resolution, and writing them into its policy
// raced and handed one model's shifts to another's later reader (server-race-flakes).
func TestResolvingAProfileLeavesTheSharedCatalogAsDecoded(t *testing.T) {
	root, _ := compactGeneratorFixture(t)
	var index modelIndex
	testcheck.NoError(t, readJSON(filepath.Join(root, "model_index.json"), &index))
	catalog := testcheck.Must(lookupCatalogProfile(index.ClassName))(t)
	if catalog.Rotary == nil {
		t.Fatal("the fixture's catalog profile holds no rotary policy to share")
	}
	decoded := *catalog.Rotary
	profile := testcheck.Must(ResolveProfile(root))(t)
	if profile.Rotary == nil || profile.Rotary.Shift == decoded.Shift && profile.Rotary.TrainingShift == decoded.TrainingShift {
		t.Fatalf("the fixture's scheduler shifts are the catalog's own (%v, %v), so a write into the catalog would not show", decoded.Shift, decoded.TrainingShift)
	}
	if !reflect.DeepEqual(*catalog.Rotary, decoded) {
		t.Errorf("resolving a model wrote its scheduler shifts (%v, %v) into the catalog every resolution shares, which held (%v, %v)",
			catalog.Rotary.Shift, catalog.Rotary.TrainingShift, decoded.Shift, decoded.TrainingShift)
	}
}

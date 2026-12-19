package evaluation

import (
	"slices"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

func TestQwen4BridgeAuditBindsQualifiedEncoderAndFreshFamilies(t *testing.T) {
	t.Parallel()
	donor := testcheck.Must(artifact.ParseID("recipe:sha256:5b211e325d7054858d3e05d3b3c362c9e479bc90aa939f29c2085f0370b4e7ec"))(t)
	native := testutil.ArtifactID(t, artifact.KindRecipe, "MOSS")
	slice := testutil.ArtifactID(t, artifact.KindProfile, "slice")
	used, fresh := []string{"fit", "open", "comparison"}, []string{"a", "b", "c", "d", "e"}
	outcomes := map[string]bool{"left": true, "right": false}
	families := map[string]string{"left": "open", "right": "open"}
	bind := func(id artifact.ID, sealed []string) (BridgeAudit, error) {
		return Qwen4BridgeAudit(id, native, slice, used, sealed, outcomes, families)
	}
	a := testcheck.Must(bind(donor, fresh))(t)
	if a.Layer != 40 || a.Fallback != native || a.Encoder != donor || a.Slice != slice || a.Rule.FewestFamilies != 5 || a.Fresh != 5 || a.Development.Possible() || a.Development.BestTail != 0.5 {
		t.Fatal("changed contract or counted two directions independently", a)
	}
	for _, v := range [][]string{fresh[:4], append(slices.Clone(fresh), "fit"), append(slices.Clone(fresh), "open"), append(slices.Clone(fresh), "comparison"), append(slices.Clone(fresh), "a")} {
		if _, err := bind(donor, v); err == nil {
			t.Error("accepted stale or insufficient families", v)
		}
	}
	if _, err := bind(testutil.ArtifactID(t, artifact.KindRecipe, "other donor"), fresh); err == nil {
		t.Fatal("accepted wrong recipe")
	}
	families["left"] = "a"
	if _, err := bind(donor, fresh); err == nil {
		t.Fatal("accepted sealed reading")
	}
	families["left"] = "open"
	for _, v := range []bool{true, false} {
		outcomes["left"], outcomes["right"] = v, v
		if _, err := bind(donor, fresh); err == nil {
			t.Fatal("accepted constant native readings")
		}
	}
}

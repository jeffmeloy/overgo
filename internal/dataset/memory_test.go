package dataset

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// TestSharedMemoryCollisionsRespectReleasedRolesAndProjectScope forces
// complete collisions and checks that development never populates fit.
func TestSharedMemoryCollisionsRespectReleasedRolesAndProjectScope(t *testing.T) {
	t.Parallel()
	source := testutil.ArtifactID(t, artifact.KindDataset, "released")
	view := func(role, id string, family int) Membership {
		t.Helper()
		return testcheck.Must(NewMembership(source, 0, role, []Record{{ID: id, Group: fmt.Sprintf("%016x%048x", family, 0)}}))(t)
	}
	fit := view(SliceViewFit, "a", 0)
	dev := view(SliceViewDevelopment, "b", 1)
	sealed := view(SliceViewAudit, "sealed", 3)
	text := func(s string) ReferenceTurn { return ReferenceTurn{Kind: TurnText, Role: RoleUser, Text: s} }
	records := map[string][]ReferenceTurn{
		"a":      {text("Ada"), text("ADA"), text("Bob")},
		"b":      {text("ada"), text("Cara"), {Role: RoleUser, Kind: "image", Text: "secret"}, text("Dan Eve"), text("Dan Eve")},
		"sealed": {text("Eve")},
		"other":  {text("Bob")},
	}
	read := func(id string) []ReferenceTurn {
		if id != "a" && id != "b" {
			t.Fatalf("read withheld conversation %q", id)
		}
		return records[id]
	}
	study := func(layout MemoryLayout) MemoryReport {
		t.Helper()
		return *testcheck.Must(layout.Measure(t.Context(), fit, dev, read))(t)
	}
	layout := MemoryLayout{Project: "first", Revision: "v1", Rows: 1}
	first := study(layout)
	f, d := first.Fit, first.Development
	if f.Keys != 3 || f.Distinct != 2 || f.Common != 1 || f.Aliases != 1 || f.InFit != 0 || f.Collisions != 1 || f.HeadCollisions != [4]int{1, 1, 1, 1} {
		t.Fatalf("fit should merge the two spellings and keep both names: %+v", f)
	}
	// The two-word key has no fit bigram to collide with, even on its repeat.
	if d.Keys != 8 || d.Distinct != 5 || d.Common != 3 || d.InFit != 1 || d.Collisions != 3 || d.HeadCollisions != [4]int{3, 3, 3, 3} {
		t.Fatalf("development should hit Ada and collide for three new names: %+v", d)
	}
	for _, other := range []MemoryLayout{{"other", "v1", 1}, {"first", "v2", 1}, {"first", "v1", 65536}} {
		got := study(other)
		if got.Fit.Binding == f.Binding || got.Development.Binding == d.Binding {
			t.Errorf("layout %v reused another projection", other)
		}
	}
	records["sealed"][0].Text = "a different withheld family"
	records["other"][0].Text = "a different project"
	if study(layout) != first {
		t.Fatal("unrelated sources changed a projection")
	}
	records["b"][0] = text("  ada")
	if changed := study(layout); changed.Fit != f || changed.Development.Binding == d.Binding || changed.Development.Keys != d.Keys {
		t.Fatalf("source bytes and spans must bind independently of normalized addresses: %+v", changed)
	}
	records["b"][0] = text("ada")
	records["b"][0].Role = RoleAssistant
	if study(layout).Development.Binding == d.Binding {
		t.Fatal("changed speaker retained its binding")
	}
	bad := dev
	bad.ID = fit.ID
	for _, pair := range [][2]Membership{{dev, fit}, {fit, sealed}, {fit, bad}, {fit, view(SliceViewDevelopment, "sealed", 3)}, {fit, view(SliceViewDevelopment, "a", 1)}} {
		if _, err := layout.Measure(t.Context(), pair[0], pair[1], func(string) []ReferenceTurn { t.Fatal("read before admission"); return nil }); err == nil {
			t.Fatal("accepted stale, overlapping or sealed membership")
		}
	}
	for _, badLayout := range []MemoryLayout{{"", "v1", 1}, {"first", "", 1}, {"first", "v1", 0}} {
		if _, err := badLayout.Measure(t.Context(), fit, dev, read); err == nil {
			t.Fatalf("accepted %v", badLayout)
		}
	}
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	if report, err := layout.Measure(ctx, fit, dev, read); err == nil || report != nil {
		t.Fatal("cancelled run published a projection")
	}
	delete(records, "b")
	if report, err := layout.Measure(t.Context(), fit, dev, read); err == nil || report != nil {
		t.Fatal("missing record published a partial projection")
	}
}

// TestMemorySupportUsesOnlyPastWordsAndFrozenFitContinuations forces every
// key of an order into the same address. Only identical text can earn credit.
func TestMemorySupportUsesOnlyPastWordsAndFrozenFitContinuations(t *testing.T) {
	t.Parallel()
	source := testutil.ArtifactID(t, artifact.KindDataset, "support")
	view := func(role, id string, family int) Membership {
		return testcheck.Must(NewMembership(source, 0, role, []Record{{ID: id, Group: fmt.Sprintf("%016x%048x", family, 0)}}))(t)
	}
	fit, dev := view(SliceViewFit, "f", 0), view(SliceViewDevelopment, "d", 1)
	layout := MemoryLayout{Project: "project", Revision: "one", Rows: 1}
	type measurer interface {
		MeasureSupport(context.Context, Membership, Membership, func(string) []ReferenceTurn) (*MemoryReport, error)
	}
	probe, ok := any(layout).(measurer)
	if !ok {
		t.Fatal("an address hit alone cannot say whether the next word was available in fit")
	}
	type counts struct {
		Eligible, Missing, Ambiguous, Correct, Conflicts, Compared int
		Shuffled                                                   int `json:"shuffled_correct"`
	}
	run := func(train, eval []string) []counts {
		t.Helper()
		read := func(id string) []ReferenceTurn {
			var words []string
			switch id {
			case "f":
				words = train
			case "d":
				words = eval
			default:
				t.Fatalf("read sealed record %q", id)
			}
			turns := []ReferenceTurn{{Role: RoleSystem, Kind: TurnText, Text: "z amber"}, {Role: RoleUser, Kind: "image", Text: "z amber"}}
			for i, s := range words {
				turns = append(turns, ReferenceTurn{Role: []string{RoleUser, RoleAssistant}[i%2], Kind: TurnText, Text: s})
			}
			return turns
		}
		old := testcheck.Must(layout.Measure(t.Context(), fit, dev, read))(t)
		got := testcheck.Must(probe.MeasureSupport(t.Context(), fit, dev, read))(t)
		if old.Fit != got.Fit || old.Development != got.Development || old.Version != got.Version || old.Layout != got.Layout {
			t.Fatal("changed projection")
		}
		raw := testcheck.Must(json.Marshal(got))(t)
		if bytes.Contains(raw, []byte("amber")) {
			t.Fatal("published raw terms")
		}
		var evidence struct {
			Support []counts `json:"support"`
		}
		testcheck.NoError(t, json.Unmarshal(raw, &evidence))
		if len(evidence.Support) != 3 {
			t.Fatal("missing order", evidence)
		}
		return evidence.Support
	}
	a := run([]string{"A red", "b blue", "c red", "C blue", "a RED"}, []string{"a red", "a blue", "B blue", "c red", "z amber", "z amber", "red a", "a"})
	if a[0] != (counts{7, 3, 1, 2, 1, 3, 1}) || a[1] != (counts{}) || a[2] != (counts{}) {
		t.Fatal("fit changed, crossed turns or counted collisions", a)
	}
	b := run([]string{"one two three red", "four five six blue"}, []string{"one two three red", "one two three blue", "unknown two three red"})
	for i, c := range b {
		if c.Eligible != 9-3*i || c.Missing != 1 || c.Ambiguous != 0 || c.Correct != 7-3*i || c.Conflicts != 1 || c.Compared != c.Correct+c.Conflicts {
			t.Fatal("wrong prefix or coverage", i, c)
		}
	}
	if b[2].Shuffled != 1 {
		t.Fatal("shuffled the answer instead of the previous key", b)
	}
	c := run([]string{"one two three red"}, []string{"one two three red"})
	if c[2].Correct != 1 || c[2].Compared != 0 || c[2].Shuffled != 0 {
		t.Fatal("compared a singleton to itself", c)
	}
}

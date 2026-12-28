package auditsupply

import (
	"fmt"
	"math"
	"reflect"
	"slices"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/evaluation"
	"overgo/internal/overgodbtest"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

func caption(id, prompt string) evaluation.TIFAItem {
	return evaluation.TIFAItem{ID: id, Caption: prompt, Questions: []evaluation.TIFAQuestion{{Question: "photo?", Choices: []string{"yes", "no"}, Answer: "yes"}}}
}

// TestHeldoutFamiliesExcludeRelatedControls keeps reserved object pairs,
// duplicate captions and previous renders out even through another source ID.
func TestHeldoutFamiliesExcludeRelatedControls(t *testing.T) {
	t.Parallel()
	pairs := [][2]string{{"paintskill_1", "paintskill_2"}}
	items := []evaluation.TIFAItem{
		caption("paintskill_extra", "a photo of box and cup; box is behind cup"),
		caption("coco_link", "A PHOTO OF BOX AND CUP; BOX IS BEHIND CUP"),
		caption("coco_old", "the old caption"),
		caption("coco_copy", "The  old caption"),
		caption("coco_new", "one new caption"),
		caption("coco_again", "ONE NEW CAPTION"),
		caption("drawbench_new", "a different caption"),
		caption("paintskill_1", "a photo of cup and box; cup is above box"),
		caption("paintskill_2", "a photo of cup and box; cup is below box"),
	}
	previous := []string{"coco_old"}
	got := testcheck.Must(group(items, previous, pairs))(t).fresh
	if len(got) != 2 || got[0].ID != "coco_again" || got[1].ID != "drawbench_new" || !reflect.DeepEqual(got[1], items[6]) {
		t.Fatal("expected one representative of each fresh family", got)
	}
	slices.Reverse(items)
	if again := testcheck.Must(group(items, previous, pairs))(t).fresh; !reflect.DeepEqual(again, got) {
		t.Fatal("source order changed the panel")
	}
	if _, err := group(items, []string{"missing"}, pairs); err == nil {
		t.Fatal("missing prior exposure was ignored")
	}
	if _, err := group(items[1:], previous, pairs); err == nil {
		t.Fatal("absent control case was ignored")
	}
}

// TestAuditPanelsUseOnlyUnspentFamilies checks the guard used before
// rendering. A partially recorded draw consumes its whole family even without
// a judgment, a closed study's stored panel keeps its families, and refresh
// changes the manifest.
func TestAuditPanelsUseOnlyUnspentFamilies(t *testing.T) {
	t.Parallel()
	_, store := overgodbtest.DataRoot(t)
	var items []evaluation.TIFAItem
	for i := range 15 {
		items = append(items, caption(fmt.Sprintf("item%02d", i), fmt.Sprintf("caption %d", i)))
	}
	s := Sample{Source: testutil.ArtifactID(t, artifact.KindFile, "questions"), Control: testutil.ArtifactID(t, artifact.KindProfile, "controls"), Eligible: 15, Items: items[:5]}
	s.families = testcheck.Must(group(items, nil, nil))(t)
	initial := testcheck.Must(s.Inventory(t.Context(), store))(t)
	var log strings.Builder
	testcheck.NoError(t, s.Check(&log, initial, 0.46))
	for _, effect := range []float64{0, 0.45, math.NaN(), 0.51} {
		if s.Check(&log, initial, effect) == nil {
			t.Fatal("invalid or undetectable effect", effect)
		}
	}
	document := func(kind artifact.Kind, schema string, value any) artifact.Content {
		return testcheck.Must(artifact.JSONContent(artifact.DocumentContract{Kind: kind, MediaType: artifact.JSONMediaType, Schema: schema}, value))(t)
	}
	drawn := func(name string) []map[string]string { return []map[string]string{{"family": name}} }
	testcheck.Must(store.Commit(t.Context(), artifact.Batch{Key: "exposure", Contents: []artifact.Content{
		document(artifact.KindFile, "overgo.image-gen-input.v1", map[string]string{"prompt": "CAPTION 0"}),
		document(artifact.KindProfile, weightPanelSchema, map[string]any{"depth": drawn("item00"), "retention": drawn("item14")}),
		document(artifact.KindEvidence, weightAuditSchema, map[string]any{"depth": drawn("item07"), "retention": drawn("item08")}),
	}}))(t)
	next := testcheck.Must(s.Inventory(t.Context(), store))(t)
	if next.Spent != 3 || next.Weight != 2 || next.Reserved != 1 || next.Manifest == initial.Manifest {
		t.Fatalf("exposure lost or double counted: %+v", next)
	}
	log.Reset()
	if s.Check(&log, next, 0.46) == nil || !strings.Contains(log.String(), "4 unspent") {
		t.Fatal("reopened a spent family", log.String())
	}
	s.Items = items[1:6]
	testcheck.NoError(t, s.Check(&log, next, 0.46))
}

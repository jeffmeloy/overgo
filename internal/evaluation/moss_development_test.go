package evaluation

import (
	"fmt"
	"reflect"
	"slices"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataset"
	"overgo/internal/strictjson"
	"overgo/internal/testcheck"
)

// TestMOSSDevelopmentPairsHoldBothDirectionsAndFreshViews checks that text and answer position cannot distinguish opposite pictures.
func TestMOSSDevelopmentPairsHoldBothDirectionsAndFreshViews(t *testing.T) {
	t.Parallel()
	var in ControlSliceInputs
	testcheck.NoError(t, strictjson.DecodeBytes(mossControlSliceJSON, &in))
	var rows []tifaRow
	for i := range 100 {
		a, b := "above", "below"
		if i%2 == 1 {
			a, b = "left", "right"
		}
		for _, d := range [][2]string{{a, b}, {b, a}} {
			id := fmt.Sprintf("paintskill_fixture_%d_%s", i, d[0])
			text := fmt.Sprintf("a photo of cup and box%d; cup is %s box%d", i, d[0], i)
			rows = append(rows, tifaRow{ID: id, Caption: text, Question: "is this a photo?", Category: "attribute", Answer: "yes", Choices: []string{"yes", "no"}},
				tifaRow{ID: id, Caption: text, Question: "is the cup " + d[0] + " or " + d[1] + "?", Category: "spatial", Answer: d[0], Choices: []string{d[0], d[1], "behind", "in front"}})
		}
	}
	panel := testcheck.Must(pairMOSSDevelopment(in, rows))(t)
	if len(panel.Draws) != 2*panel.Families[dataset.SliceViewDevelopment] || len(panel.Draws) < 2*GroupedGainRule().FewestFamilies {
		t.Fatalf("development %v", panel.Families)
	}
	seen := map[uint64]bool{}
	for i := 0; i < len(panel.Draws); i += 2 {
		a, b := panel.Draws[i], panel.Draws[i+1]
		grouped := testcheck.Must(dataset.GroupRelated([]dataset.RelatedRecord{{ID: a.Item.ID, Keys: []string{"pair"}}, {ID: b.Item.ID, Keys: []string{"pair"}}}))(t)
		if grouped[0].Group != a.Family || a.Family != b.Family || testcheck.Must(dataset.FamilyView(a.Family))(t) != dataset.SliceViewDevelopment || a.Seed != b.Seed || seen[a.Seed] {
			t.Fatalf("wrong or repeated pair: %+v %+v", a, b)
		}
		seen[a.Seed] = true
		if len(a.Item.Questions) != 2 || len(b.Item.Questions) != 2 || a.Item.Caption == b.Item.Caption {
			t.Fatal("missing opposite control")
		}
		for j, q := range a.Item.Questions {
			partner := b.Item.Questions[j]
			if q.Question != partner.Question || !slices.Equal(q.Choices, partner.Choices) || (q.Answer == partner.Answer) != (j == 0) {
				t.Fatalf("leaking pair %+v %+v", q, partner)
			}
		}
	}
	slices.Reverse(rows)
	if !reflect.DeepEqual(panel, testcheck.Must(pairMOSSDevelopment(in, rows))(t)) {
		t.Fatal("source order determined choices or views")
	}
	in.Sources[0].Excluded = append(in.Sources[0].Excluded, panel.Draws[0].Item.ID)
	filtered := testcheck.Must(pairMOSSDevelopment(in, rows))(t)
	if filtered.ID == panel.ID || len(filtered.Draws) != len(panel.Draws)-2 || slices.ContainsFunc(filtered.Draws, func(d DevelopmentDraw) bool { return d.Family == panel.Draws[0].Family }) {
		t.Fatal("excluded item left its family in the panel")
	}
	in.Sources[0].Licence = artifact.ID{}
	if result, err := pairMOSSDevelopment(in, rows); err == nil || result.ID.Valid() || len(result.Draws) != 0 {
		t.Fatal("unlicensed input exposed draws")
	}
}

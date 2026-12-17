package evaluation

import (
	"fmt"
	"reflect"
	"slices"
	"testing"
)

// TestWeightPanelReservesFreshFamiliesBeforeDrawing checks the order of the
// two panels, shared depth prompts and separate source noise.
func TestWeightPanelReservesFreshFamiliesBeforeDrawing(t *testing.T) {
	t.Parallel()
	type trial interface {
		weightDraws([]TIFAItem) ([]DevelopmentDraw, []DevelopmentDraw, []uint64, error)
	}
	n := GroupedGainRule().FewestFamilies
	items := make([]TIFAItem, 2*n+1)
	for i := range items {
		id := fmt.Sprintf("caption_%d", i)
		items[i] = TIFAItem{ID: id, Caption: "fresh " + id, Questions: []TIFAQuestion{{Question: "visible?", Choices: []string{"yes", "no"}, Answer: "yes"}}}
	}
	sample := TIFASample{Items: items[:1], Cases: 1, Eligible: len(items)}
	plan, ok := any(sample).(trial)
	if !ok {
		t.Fatal("the held-out sample reserves no independent depth and retention families")
	}
	fresh := items[1:]
	depth, retained, sources, err := plan.weightDraws(fresh)
	if err != nil || len(depth) != n || len(retained) != n || len(sources) != n {
		t.Fatal("wrong family allocation", err)
	}
	seen := map[uint64]bool{}
	for i, draw := range slices.Concat(depth, retained) {
		if !reflect.DeepEqual(draw.Item, fresh[i]) || draw.Family != fresh[i].ID || seen[draw.Seed] {
			t.Fatal("changed order, family, question or repeated noise", i)
		}
		seen[draw.Seed] = true
	}
	for _, seed := range sources {
		if seen[seed] {
			t.Fatal("a depth source reused trial noise")
		}
		seen[seed] = true
	}
	d, r, s, err := plan.weightDraws(fresh)
	if err != nil || !reflect.DeepEqual(d, depth) || !reflect.DeepEqual(r, retained) || !slices.Equal(s, sources) {
		t.Fatal("changed replay", err)
	}
	if _, _, _, err := plan.weightDraws(fresh[1:]); err == nil {
		t.Fatal("allowed an incomplete trial")
	}
	for _, replacement := range []TIFAItem{items[0], fresh[0], {ID: "alias", Caption: items[0].Caption, Questions: items[0].Questions}, {}} {
		bad := slices.Clone(fresh)
		bad[n] = replacement
		if _, _, _, err := plan.weightDraws(bad); err == nil {
			t.Fatal("allowed reused or absent family", replacement.ID)
		}
	}
}

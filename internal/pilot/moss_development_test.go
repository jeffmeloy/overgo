package pilot

import (
	"encoding/json"
	"fmt"
	"math"
	"reflect"
	"slices"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/composition"
	"overgo/internal/dataset"
	"overgo/internal/evaluation"
	"overgo/internal/overgodbtest"
	"overgo/internal/strictjson"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// TestTheMOSSControlSliceFreezesWithConfirmedLevels requires a judged native evaluation before any progression.
func TestTheMOSSControlSliceFreezesWithConfirmedLevels(t *testing.T) {
	t.Parallel()
	var in ControlSliceInputs
	testcheck.NoError(t, strictjson.DecodeBytes(mossControlSliceJSON, &in))
	if in.Protocol.NativeDevelopment.Kind() != artifact.KindEvaluation || len(in.Cases) != 0 {
		t.Fatal("control slice has no native development evaluation")
	}
	// Only the local source supplies actual prompts. Use opposite fixture
	// captions to exercise the declared protocol without opening the store.
	in.Protocol.Uncertainty = evaluation.GroupedGainRule()
	for i := range 100 {
		for _, direction := range [][2]string{{"above", "below"}, {"below", "above"}} {
			name := fmt.Sprintf("fixture_%d_", i)
			in.Cases = append(in.Cases, SliceCase{Name: name + direction[0], Source: in.Sources[0].Name, Item: name + direction[0], Prompt: fmt.Sprintf("cup %s box %d", direction[0], i), Seed: uint64(i + 1), Swaps: name + direction[1], Categories: []string{"attribute", "spatial"}, Protected: i%2 == 0})
		}
	}
	frozen := testcheck.Must(FreezeControlSlice(in))(t)
	if frozen.Declaration.Protocol.NativeDevelopment != in.Protocol.NativeDevelopment || frozen.Declaration.AuditReader != AuditReaderRefused || len(frozen.Declaration.Families) != len(in.Cases)/2 {
		t.Fatal("native evidence or paired family lost")
	}
	seen := map[uint64]composition.SearchView{}
	for _, view := range []composition.SearchView{composition.FitView, composition.DevelopmentView, composition.ComparisonView} {
		cases := frozen.Cases(view)
		if len(cases)%2 != 0 || len(cases) < 2*in.Protocol.Uncertainty.FewestFamilies {
			t.Fatalf("unusable view %v", view)
		}
		for i := 0; i < len(cases); i += 2 {
			a, b := cases[i], cases[i+1]
			if _, held := seen[a.Seed]; held || a.Seed != b.Seed || a.Swaps != b.Name {
				t.Fatalf("mismatched or reused seed %d", a.Seed)
			}
			seen[a.Seed] = view
		}
	}
	var wire map[string]json.RawMessage
	testcheck.NoError(t, json.Unmarshal(testcheck.Must(json.Marshal(in.Protocol))(t), &wire))
	if len(wire["native_receipt"]) == 0 {
		t.Fatal("native panel has no bound receipt")
	}
	delete(wire, "native_receipt")
	in.Protocol = SliceProtocol{}
	testcheck.NoError(t, json.Unmarshal(testcheck.Must(json.Marshal(wire))(t), &in.Protocol))
	if other, err := FreezeControlSlice(in); err == nil || other.Declaration.ID.Valid() {
		t.Fatal("native evaluation without its matching receipt froze a slice")
	}
}

func mossFixtureRows(t *testing.T) (ControlSliceInputs, []evaluation.TIFARow) {
	t.Helper()
	var in ControlSliceInputs
	testcheck.NoError(t, strictjson.DecodeBytes(mossControlSliceJSON, &in))
	var rows []evaluation.TIFARow
	for i := range 100 {
		a, b := "above", "below"
		if i%2 == 1 {
			a, b = "left", "right"
		}
		for _, d := range [][2]string{{a, b}, {b, a}} {
			id := fmt.Sprintf("paintskill_fixture_%d_%s", i, d[0])
			text := fmt.Sprintf("a photo of cup and box%d; cup is %s box%d", i, d[0], i)
			rows = append(rows, evaluation.TIFARow{ID: id, Caption: text, Question: "is this a photo?", Category: "attribute", Answer: "yes", Choices: []string{"yes", "no"}},
				evaluation.TIFARow{ID: id, Caption: text, Question: "is the cup " + d[0] + " or " + d[1] + "?", Category: "spatial", Answer: d[0], Choices: []string{d[0], d[1], "behind", "in front"}})
		}
	}
	return in, rows
}

// TestMOSSDevelopmentPairsHoldBothDirectionsAndFreshViews checks that text and answer position cannot distinguish opposite pictures.
func TestMOSSDevelopmentPairsHoldBothDirectionsAndFreshViews(t *testing.T) {
	t.Parallel()
	in, rows := mossFixtureRows(t)
	panel := testcheck.Must(pairMOSSDevelopment(in, rows))(t)
	if len(panel.Draws) != 2*panel.Families[dataset.SliceViewDevelopment] || len(panel.Draws) < 2*evaluation.GroupedGainRule().FewestFamilies {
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

// TestMOSSComparisonBindsFreshFamiliesAndFrozenArms challenges the held
// membership, paired questions, original settings and distinct choices.
func TestMOSSComparisonBindsFreshFamiliesAndFrozenArms(t *testing.T) {
	t.Parallel()
	in, rows := mossFixtureRows(t)
	panel := testcheck.Must(pairMOSSDevelopment(in, rows))(t)
	slice := testcheck.Must(FreezeControlSlice(panel.inputs))(t)
	cases := slice.Cases(composition.ComparisonView)
	search := PilotSearch{Receipt: testutil.ArtifactID(t, artifact.KindEvidence, "search"), Slice: slice.Declaration.ID, Fixed: pilotChoice{Arm: "ridge"}, Combined: pilotChoice{Arm: "ridge"}}
	native := pilotEncoder(func(prompt string) (string, []int, []int, error) {
		rendered := "[" + prompt + "]"
		var ids, ends []int
		for i := range len(rendered) {
			ids = append(ids, int(rendered[i]))
			ends = append(ends, i+1)
		}
		return rendered, ids, ends, nil
	})
	template := testcheck.Must(artifact.JSONContent(artifact.JSONContract(artifact.KindFile, "draw"), map[string]any{"prompt": "earlier prompt", "seed": 123, "width": 512, "negative_prompt": ""}))(t)
	makePanel := func() (pilotComparison, error) {
		return slice.comparisonInputs(search, panel, template, native, native)
	}
	result := testcheck.Must(makePanel())(t)
	if len(result.Draws) != len(cases) || len(result.Draws) != 2*panel.Families[dataset.SliceViewComparison] || !slices.Equal(result.Arms, []string{"native", "ridge"}) {
		t.Fatal("wrong cases or duplicate arm", result.Arms, len(result.Draws))
	}
	for i, c := range cases {
		d := result.Draws[i]
		if d.Item.ID != c.Name || d.Seed != c.Seed || d.Item.Caption != c.Prompt || len(d.Item.Questions) != 2 ||
			testcheck.Must(dataset.FamilyView(d.Family))(t) != dataset.SliceViewComparison || result.Pairs[i].Case != testcheck.Must(artifact.JSONID(artifact.KindEvidence, c))(t) {
			t.Fatal("unsealed the wrong case", i)
		}
		var fields map[string]any
		testcheck.NoError(t, json.Unmarshal(result.Requests[i], &fields))
		if fields["prompt"] != c.Prompt || fields["seed"] != float64(c.Seed) || fields["width"] != float64(512) || fields["negative_prompt"] != "" {
			t.Fatal("comparison changed request settings", fields)
		}
	}
	search.Combined.Arm = "robust"
	if fresh := testcheck.Must(makePanel())(t); !slices.Equal(fresh.Arms, []string{"native", "ridge", "robust"}) {
		t.Fatal("lost second choice")
	}
	for _, name := range []string{"shuffled-match", "donor-control", "extra"} {
		search.Combined.Arm = name
		if _, err := makePanel(); err == nil {
			t.Fatal("admitted diagnostic or foreign arm", name)
		}
	}
	search.Combined.Arm = "native"
	search.Fixed.Arm = "native"
	if fresh := testcheck.Must(makePanel())(t); !slices.Equal(fresh.Arms, []string{"native"}) {
		t.Fatal("duplicate retained native")
	}
	search.Receipt = artifact.ID{}
	if _, err := makePanel(); err == nil {
		t.Fatal("missing freeze accepted")
	}
	search.Receipt = testutil.ArtifactID(t, artifact.KindEvidence, "search")
	slice.search[composition.ComparisonView][0] = slice.Cases(composition.DevelopmentView)[0]
	if _, err := makePanel(); err == nil {
		t.Fatal("spent development family admitted to comparison")
	}
}

// TestTIFASamplingExcludesRelatedControlFamilies keeps reserved object pairs,
// duplicate captions and previous renders out even through another source ID.
func TestTIFASamplingExcludesRelatedControlFamilies(t *testing.T) {
	t.Parallel()
	in, rows := mossFixtureRows(t)
	panel := testcheck.Must(pairMOSSDevelopment(in, rows))(t)
	question := evaluation.TIFAQuestion{Question: "photo?", Choices: []string{"yes", "no"}, Answer: "yes"}
	caption := func(id, prompt string) evaluation.TIFAItem {
		return evaluation.TIFAItem{ID: id, Caption: prompt, Questions: []evaluation.TIFAQuestion{question}}
	}
	items := []evaluation.TIFAItem{
		caption("paintskill_extra", "a photo of box0 and cup; box0 is behind cup"),
		caption("coco_link", "A PHOTO OF BOX0 AND CUP; BOX0 IS BEHIND CUP"),
		caption("coco_old", "the old caption"),
		caption("coco_copy", "The  old caption"),
		caption("coco_new", "one new caption"),
		caption("coco_again", "ONE NEW CAPTION"),
		caption("drawbench_new", "a different caption"),
	}
	for _, c := range panel.inputs.Cases {
		items = append(items, caption(c.Item, c.Prompt))
	}
	previous := []string{"coco_old"}
	got := testcheck.Must(panel.heldoutFamilies(items, previous))(t).fresh
	if len(got) != 2 || got[0].ID != "coco_again" || got[1].ID != "drawbench_new" || !reflect.DeepEqual(got[1].Questions, []evaluation.TIFAQuestion{question}) {
		t.Fatal("expected one representative of each fresh family", got)
	}
	slices.Reverse(items)
	if again := testcheck.Must(panel.heldoutFamilies(items, previous))(t).fresh; !reflect.DeepEqual(again, got) {
		t.Fatal("source order changed the panel")
	}
	if _, err := panel.heldoutFamilies(items, []string{"missing"}); err == nil {
		t.Fatal("missing prior exposure was ignored")
	}
	if _, err := panel.heldoutFamilies(items[1:], previous); err == nil {
		t.Fatal("absent control case was ignored")
	}
}

// TestAuditPanelsUseOnlyUnspentFamilies checks the same guard used before
// rendering and freezing. A partially recorded draw consumes its whole
// family even without a judgment, and refresh changes the manifest.
func TestAuditPanelsUseOnlyUnspentFamilies(t *testing.T) {
	t.Parallel()
	_, store := overgodbtest.DataRoot(t)
	s := TIFASample{Source: testutil.ArtifactID(t, artifact.KindFile, "questions"), Control: testutil.ArtifactID(t, artifact.KindProfile, "controls")}
	s.families.byItem = map[string]string{}
	s.families.byPrompt = map[string]string{}
	for i := range 15 {
		id := fmt.Sprintf("item%d", i)
		s.families.fresh = append(s.families.fresh, evaluation.TIFAItem{ID: id, Caption: id, Questions: []evaluation.TIFAQuestion{{Question: "photo?"}}})
		s.families.byItem[id] = id
		s.families.byPrompt[promptKey(id)] = id
	}
	s.Eligible, s.Cases = 15, 5
	s.Items, s.remaining = s.families.fresh[:5], s.families.fresh[5:]
	initial := testcheck.Must(s.AuditSupply(t.Context(), store))(t)
	var log strings.Builder
	for _, weight := range []bool{false, true} {
		testcheck.NoError(t, s.CheckPanels(&log, initial, weight, 0.46))
		for _, effect := range []float64{0, 0.45, math.NaN(), 0.51} {
			if s.CheckPanels(&log, initial, weight, effect) == nil {
				t.Fatal("invalid or undetectable effect", effect)
			}
		}
	}
	input := testcheck.Must(artifact.JSONContent(artifact.JSONContract(artifact.KindFile, "overgo.image-gen-input.v1"), map[string]string{"prompt": "ITEM5"}))(t)
	panel := testcheck.Must(artifact.JSONContent(weightPanelContract, weightPanel{
		Package: testutil.ArtifactID(t, artifact.KindEvidence, "package"), Scorecard: s.Control, Control: s.Control,
		Base: testutil.ArtifactID(t, artifact.KindRecipe, "base"), Teacher: s.Source, Adapter: s.Source, Graph: s.Control, Template: s.Source,
		Judge: evaluation.MediaRuntime{Model: testutil.ArtifactID(t, artifact.KindModel, "judge"), Recipe: testutil.ArtifactID(t, artifact.KindRecipe, "judge")},
		Depth: []DevelopmentDraw{{Family: "item5"}}, Retention: []DevelopmentDraw{{Family: "item14"}},
	}))(t)
	testcheck.Must(store.Commit(t.Context(), artifact.Batch{Key: "exposure", Contents: []artifact.Content{input, panel}}))(t)
	next := testcheck.Must(s.AuditSupply(t.Context(), store))(t)
	if next.Spent != 1 || next.Reserved != 1 || next.Manifest == initial.Manifest {
		t.Fatalf("exposure lost or double counted: %+v", next)
	}
	log.Reset()
	if s.CheckPanels(&log, next, true, 0.5) == nil || strings.Count(log.String(), "4 unspent") != 2 {
		t.Fatal("reopened a weight panel", log.String())
	}
	testcheck.NoError(t, s.CheckPanels(&log, next, false, 0.46))
}

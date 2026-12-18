package pilot

import (
	"encoding/json"
	"errors"
	"os"
	"slices"
	"strings"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/composition"
	"overgo/internal/englishnorm"
	"overgo/internal/evaluation"
	"overgo/internal/jsonfile"
	"overgo/internal/runrecord"
	"overgo/internal/strictjson"
	"overgo/internal/testcheck"
)

// TestControlSliceKeepsSearchFamiliesAndSealedViewsDisjoint holds the control slice (control-study/slice) on a fixture
// of two sources whose cases include relation swaps, protected cases, near duplicates across sources and several
// cases of one source item:
//   - every family lies in one view, and related cases (one item, the same words, a relation swap) share their view
//   - no case appears in two views, and the search views hold every non-audit case and no audit case
//   - no value of composition.SearchView yields an audit family's case, and the audit reader is the declared refusal
//   - the digest is the same for the same inputs in any order, and changes with any bound identity, prompt, seed or
//     family assignment
//   - missing permissions, inputs or usable splits decline by name and freeze nothing
func TestControlSliceKeepsSearchFamiliesAndSealedViewsDisjoint(t *testing.T) {
	t.Parallel()
	var inputs ControlSliceInputs
	testcheck.NoError(t, jsonfile.DecodeStrict("testdata/control_slice.json", &inputs))
	slice := testcheck.Must(FreezeControlSlice(inputs))(t)

	viewOf := map[artifact.ID]composition.SliceView{}
	for _, family := range slice.Declaration.Families {
		for _, digest := range family.Cases {
			if _, twice := viewOf[digest]; twice {
				t.Errorf("case %s is in two families", digest)
			}
			viewOf[digest] = family.View
		}
	}
	caseView := map[string]composition.SliceView{}
	for _, item := range inputs.Cases {
		view, declared := viewOf[testcheck.Must(artifact.JSONID(artifact.KindEvidence, item))(t)]
		if !declared {
			t.Fatalf("case %s is in no family", item.Name)
		}
		caseView[item.Name] = view
	}
	audited := 0
	for _, view := range caseView {
		if _, searchable := view.Search(); !searchable {
			audited++
		}
	}
	if audited == 0 || audited == len(inputs.Cases) {
		t.Fatalf("the fixture puts %d of %d cases in the audit view; the property needs both sides", audited, len(inputs.Cases))
	}

	// Related cases share their view: the same item, the same words, a relation swap.
	words := func(prompt string) string { return strings.Join(strings.Fields(englishnorm.Text(prompt)), " ") }
	for _, left := range inputs.Cases {
		for _, right := range inputs.Cases {
			related := left.Item != "" && left.Source == right.Source && left.Item == right.Item ||
				words(left.Prompt) == words(right.Prompt) || left.Swaps == right.Name
			if related && caseView[left.Name] != caseView[right.Name] {
				t.Errorf("related cases %s (%s) and %s (%s) lie in two views", left.Name, caseView[left.Name], right.Name, caseView[right.Name])
			}
		}
	}

	// The search views hold every non-audit case once and no audit case; nothing names the audit view.
	seen := map[string]composition.SliceView{}
	for _, search := range []composition.SearchView{composition.FitView, composition.DevelopmentView, composition.ComparisonView, {}} {
		for _, item := range slice.Cases(search) {
			if earlier, twice := seen[item.Name]; twice {
				t.Errorf("case %s is read through the %s and %s views", item.Name, earlier, search.View())
			}
			seen[item.Name] = search.View()
			if caseView[item.Name] != search.View() {
				t.Errorf("the %q view yields case %s of the %s view", search.View(), item.Name, caseView[item.Name])
			}
		}
	}
	if len(seen) != len(inputs.Cases)-audited {
		t.Errorf("the search views yield %d cases, want the %d outside the audit view", len(seen), len(inputs.Cases)-audited)
	}
	if slice.Declaration.AuditReader != AuditReaderRefused {
		t.Errorf("audit reader = %q, want the declared refusal", slice.Declaration.AuditReader)
	}

	// The digest binds every identity, prompt, seed and assignment, and not the order the inputs come in.
	reordered := inputs
	reordered.Cases = slices.Clone(inputs.Cases)
	slices.Reverse(reordered.Cases)
	if again := testcheck.Must(FreezeControlSlice(reordered))(t); again.Declaration.ID != slice.Declaration.ID {
		t.Errorf("the same cases in another order freeze %s, not %s", again.Declaration.ID, slice.Declaration.ID)
	}
	other := func(id artifact.ID) artifact.ID {
		return testcheck.Must(artifact.IdentifyBytes(id.Kind(), []byte("other "+id.String())))(t)
	}
	for _, change := range []struct {
		name   string
		change func(*ControlSliceInputs)
	}{
		{"native model", func(in *ControlSliceInputs) { in.Native.Model = other(in.Native.Model) }},
		{"control recipe", func(in *ControlSliceInputs) { in.Control.Recipe = other(in.Control.Recipe) }},
		{"kernels", func(in *ControlSliceInputs) { in.Kernels = other(in.Kernels) }},
		{"terms", func(in *ControlSliceInputs) { in.Sources[0].Licence = other(in.Sources[0].Licence) }},
		{"prompt", func(in *ControlSliceInputs) { in.Cases[0].Prompt += " At noon." }},
		{"seed", func(in *ControlSliceInputs) { in.Cases[0].Seed++ }},
	} {
		changed := inputs
		changed.Sources, changed.Cases = slices.Clone(inputs.Sources), slices.Clone(inputs.Cases)
		change.change(&changed)
		frozen, err := FreezeControlSlice(changed)
		if err != nil {
			t.Errorf("%s: %v", change.name, err)
			continue
		}
		if frozen.Declaration.ID == slice.Declaration.ID {
			t.Errorf("changing the %s left the digest %s", change.name, slice.Declaration.ID)
		}
	}

	// A case whose family another name moves to another view moves the digest with it.
	moved := false
	for at, item := range inputs.Cases {
		if item.Swaps != "" || item.Item != "" || moved {
			continue
		}
		renamed := inputs
		renamed.Cases = slices.Clone(inputs.Cases)
		renamed.Cases[at].Name += "-renamed"
		frozen, err := FreezeControlSlice(renamed)
		// A rename that leaves a view without the families its retention is judged on is declined, and moves nothing.
		var decline *ControlSliceDecline
		if errors.As(err, &decline) && len(decline.Permissions)+len(decline.Inputs) == 0 {
			continue
		}
		testcheck.NoError(t, err)
		for _, family := range frozen.Declaration.Families {
			if family.View != caseView[item.Name] && slices.Contains(family.Cases, testcheck.Must(artifact.JSONID(artifact.KindEvidence, renamed.Cases[at]))(t)) {
				moved = true
				if frozen.Declaration.ID == slice.Declaration.ID {
					t.Errorf("moving case %s from the %s to the %s view left the digest %s", item.Name, caseView[item.Name], family.View, slice.Declaration.ID)
				}
			}
		}
	}
	if !moved {
		t.Error("no renamed case of the fixture moved to another view, so a moved assignment is unchecked")
	}

	// Declines name what is missing and freeze nothing.
	unpermitted := inputs
	unpermitted.Sources = slices.Clone(inputs.Sources)
	unpermitted.Sources[0].Permit = CaseSource{}.Permit
	unbound := inputs
	unbound.Kernels = artifact.ID{}
	small := inputs
	small.Protocol.Uncertainty.FewestFamilies = len(inputs.Cases) + 1
	for _, decline := range []struct {
		name   string
		inputs ControlSliceInputs
		names  func(*ControlSliceDecline) []string
	}{
		{"permission", unpermitted, func(d *ControlSliceDecline) []string { return d.Permissions }},
		{"input", unbound, func(d *ControlSliceDecline) []string { return d.Inputs }},
		{"split", small, func(d *ControlSliceDecline) []string { return d.Splits }},
	} {
		frozen, err := FreezeControlSlice(decline.inputs)
		var declined *ControlSliceDecline
		if !errors.As(err, &declined) || len(decline.names(declined)) == 0 || frozen.Declaration.ID.Valid() || frozen.search != nil {
			t.Errorf("a missing %s froze %v with %v", decline.name, frozen.Declaration.ID, err)
		}
	}
	var missing ControlSliceInputs
	testcheck.NoError(t, strictjson.DecodeBytes(mossControlSliceJSON, &missing))
	missing.Sources[0].Licence = artifact.ID{}
	missing.Protocol.Uncertainty = evaluation.UncertaintyRule{Statistic: "fixture", FewestFamilies: 1}
	real, err := FreezeControlSlice(missing)
	var declined *ControlSliceDecline
	if !errors.As(err, &declined) || len(declined.Permissions) == 0 || len(declined.Inputs) == 0 || real.Declaration.ID.Valid() {
		t.Errorf("the MOSS slice froze %v with %v despite missing terms", real.Declaration.ID, err)
	}
}

// TestControlSliceBindsApprovedLocalInputsAndSearchLimits holds the MOSS control slice to the owner's five decisions
// (control-study/bind):
//   - the real slice binds native MOSS-Image-SFT and the serving Qwen3.5-4B (731de849) by model and recipe digest,
//     each with its licence and the owner's permit, the kernels and TIFA v1.0 by content digest, and the protocol as
//     decided. It still declines until the development draws have been judged
//   - a permit for another use, without its decision or without a full plan commit permits nothing
//   - a licence recorded on another model reaches a model only through a digest lineage: its holder another model, an
//     architecture file and weight files; a lineage without them, or held by the model itself, carries none
//   - the endpoints, the one cap on a whole search and the advancement rule are the owner's; another declines
//   - the progression's levels are distinct, their constraints groups of categories a source records, and cases carry
//     only their source's categories; without native development results by level the slice declines
//   - the search cap is the GPU time of one measured fixed-order pass on this slice, and a pass of another workload
//     or without its GPU or wall time yields none
//
// It reads the slice through the trunk's declarations alone, so with the production change undone it fails by
// assertion, not by build.
func TestControlSliceBindsApprovedLocalInputsAndSearchLimits(t *testing.T) {
	t.Parallel()
	var real ControlSliceInputs
	testcheck.NoError(t, strictjson.DecodeBytes(mossControlSliceJSON, &real))
	real.Protocol.Uncertainty = evaluation.GroupedGainRule()
	real.Protocol.NativeDevelopment = artifact.ID{}
	_, err := FreezeControlSlice(real)
	var declined *ControlSliceDecline
	if !errors.As(err, &declined) {
		t.Fatalf("the MOSS slice gave %v, want a decline pending native results", err)
	}
	if len(declined.Permissions) != 0 {
		t.Errorf("the MOSS slice lacks permissions %q despite the three bound licences and permits", declined.Permissions)
	}
	if want := []string{
		"native MOSS's judged development results by level, which confirm each level is harder than the one before and merge levels they cannot tell apart",
		"cases from an approved source", "protected rare cases", "relation swaps (reversed spatial relations)",
	}; !slices.Equal(declined.Inputs, want) {
		t.Errorf("the MOSS slice lacks inputs %q, want only the native development results and cases %q", declined.Inputs, want)
	}
	for _, bound := range []struct {
		name      string
		got, want artifact.ID
	}{
		{"native model", real.Native.Model, testcheck.Must(artifact.ParseID("model:sha256:fc5fd3cedb681bc901c4b03b9826339375bb94f7d960886833473213358f64c6"))(t)},
		{"native recipe", real.Native.Recipe, testcheck.Must(artifact.ParseID("recipe:sha256:9055169ad71c193557d96c7ddcabe16309adf194c905f21af2be9fa19d127b07"))(t)},
		{"control model", real.Control.Model, testcheck.Must(artifact.ParseID("model:sha256:731de849206bdc40565de1b8f596c0a4f581e92f2e6711eb542dbe97e8336256"))(t)},
		{"control recipe", real.Control.Recipe, testcheck.Must(artifact.ParseID("recipe:sha256:c082e9148297ef469c688850984fe15cdc1bcb69c3c8199c1124d4f7295848fd"))(t)},
		{"TIFA content", real.Sources[0].Content, testcheck.Must(artifact.ParseID("file:sha256:b793c5193552dd5690c991ce8c2aaedd144799afca757a777261e242a86dfde0"))(t)},
		{"TIFA terms", real.Sources[0].Licence, testcheck.Must(artifact.ParseID("file:sha256:c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4"))(t)},
	} {
		if bound.got != bound.want {
			t.Errorf("the MOSS slice binds the %s %s, want %s", bound.name, bound.got, bound.want)
		}
	}

	// Each change to the fixture, made on its JSON, declines naming the party or rule.
	fixture := testcheck.Must(os.ReadFile("testdata/control_slice.json"))(t)
	freeze := func(change func(document map[string]any)) (ControlSlice, *ControlSliceDecline) {
		t.Helper()
		var document map[string]any
		testcheck.NoError(t, json.Unmarshal(fixture, &document))
		change(document)
		var inputs ControlSliceInputs
		if err := strictjson.DecodeBytes(testcheck.Must(json.Marshal(document))(t), &inputs); err != nil {
			t.Fatalf("the changed fixture does not decode: %v", err)
		}
		slice, err := FreezeControlSlice(inputs)
		var declined *ControlSliceDecline
		if err != nil && !errors.As(err, &declined) {
			t.Fatalf("the changed fixture failed without a decline: %v", err)
		}
		return slice, declined
	}
	field := func(document map[string]any, path ...string) map[string]any {
		for _, name := range path {
			document = document[name].(map[string]any)
		}
		return document
	}
	names := func(reasons []string, party string) bool {
		return slices.ContainsFunc(reasons, func(reason string) bool { return strings.HasPrefix(reason, party+":") })
	}
	slice, unchanged := freeze(func(map[string]any) {})
	if unchanged != nil {
		t.Fatalf("the fixture declines: %v", unchanged)
	}
	other := func(kind artifact.Kind, label string) string {
		return testcheck.Must(artifact.IdentifyBytes(kind, []byte(label)))(t).String()
	}
	for _, change := range []struct {
		name   string
		change func(map[string]any)
		party  string
	}{
		{"a permit of another use", func(d map[string]any) { field(d, "native", "permit")["use"] = "publication" }, "native"},
		{"a permit without its decision", func(d map[string]any) { field(d, "control", "permit")["decision"] = "" }, "control"},
		{"a permit naming no full commit", func(d map[string]any) { field(d, "control", "permit")["commit"] = "b8e6d3057" }, "control"},
		{"a source without a permit", func(d map[string]any) { delete(d["sources"].([]any)[0].(map[string]any), "permit") }, "source captions"},
		{"a lineage without weights", func(d map[string]any) {
			field(d, "control")["lineage"] = map[string]any{"holder": other(artifact.KindModel, "holder"), "config": other(artifact.KindFile, "config"), "weights": []any{}}
		}, "control"},
		{"a lineage named by the model itself", func(d map[string]any) {
			field(d, "control")["lineage"] = map[string]any{"holder": field(d, "control")["model"], "config": other(artifact.KindFile, "config"), "weights": []any{other(artifact.KindTensorSet, "weights")}}
		}, "control"},
		{"a lineage whose config is a model", func(d map[string]any) {
			field(d, "native")["lineage"] = map[string]any{"holder": other(artifact.KindModel, "holder"), "config": other(artifact.KindModel, "config"), "weights": []any{other(artifact.KindTensorSet, "weights")}}
		}, "native"},
	} {
		frozen, declined := freeze(change.change)
		if declined == nil || !names(declined.Permissions, change.party) || frozen.Declaration.ID.Valid() {
			t.Errorf("%s froze %s (%v); want a decline naming %s's permission", change.name, frozen.Declaration.ID, declined, change.party)
		}
	}
	lineaged, declined := freeze(func(d map[string]any) {
		field(d, "control")["lineage"] = map[string]any{"holder": other(artifact.KindModel, "holder"), "config": other(artifact.KindFile, "config"), "weights": []any{other(artifact.KindTensorSet, "weights")}}
	})
	if declined != nil || lineaged.Declaration.ID == slice.Declaration.ID {
		t.Errorf("a full digest lineage froze %s beside %s (%v); want a slice of its own", lineaged.Declaration.ID, slice.Declaration.ID, declined)
	}
	level := func(d map[string]any, at int) map[string]any {
		return field(d, "protocol")["progression"].([]any)[at].(map[string]any)
	}
	for _, change := range []struct {
		name, input string
		change      func(map[string]any)
	}{
		{"the endpoints swapped", "the endpoints, the one-pass cap and the advancement rule", func(d map[string]any) {
			protocol := field(d, "protocol")
			protocol["primary_endpoint"], protocol["secondary_endpoint"] = protocol["secondary_endpoint"], protocol["primary_endpoint"]
		}},
		{"a cap per level", "the endpoints, the one-pass cap and the advancement rule", func(d map[string]any) {
			field(d, "protocol")["budget"] = "each level is capped at the GPU seconds of one fixed-order pass"
		}},
		{"advancement without retention", "the endpoints, the one-pass cap and the advancement rule", func(d map[string]any) {
			field(d, "protocol")["advancement"] = "a search advances when a candidate reaches the level's target"
		}},
		{"no progression", "a progression of levels", func(d map[string]any) { field(d, "protocol")["progression"] = []any{} }},
		{"a level of an invented category", `level "relations"`, func(d map[string]any) { level(d, 1)["requires"] = []any{[]any{"harder"}} }},
		{"a level with an empty constraint", `level "both"`, func(d map[string]any) { level(d, 2)["requires"] = []any{[]any{"color"}, []any{}} }},
		{"two levels of one constraint", `level "relations"`, func(d map[string]any) { level(d, 1)["requires"] = level(d, 0)["requires"] }},
		{"a case of a category its source does not record", `case "rare-2"`, func(d map[string]any) {
			d["cases"].([]any)[0].(map[string]any)["categories"] = []any{"counting"}
		}},
		{"no native development results", "native MOSS's judged development results", func(d map[string]any) { delete(field(d, "protocol"), "native_development") }},
	} {
		frozen, declined := freeze(change.change)
		if declined == nil || !slices.ContainsFunc(declined.Inputs, func(reason string) bool { return strings.HasPrefix(reason, change.input) }) || frozen.Declaration.ID.Valid() {
			t.Errorf("%s froze %s (%v); want a decline naming %s", change.name, frozen.Declaration.ID, declined, change.input)
		}
	}

	// The cap is one measured fixed-order pass on this slice.
	capper, capped := any(slice).(interface {
		SearchCap(runrecord.ResourceFitness) (time.Duration, error)
	})
	if !capped {
		t.Fatal("a frozen slice has no search cap, so a live comparison has no measured limit")
	}
	gpu := 93 * time.Second
	pass := func(workload artifact.ID, metrics ...runrecord.ResourceMetric) runrecord.ResourceFitness {
		measures := make([]runrecord.ResourceMeasure, 0, len(metrics))
		for _, metric := range metrics {
			measures = append(measures, runrecord.ResourceMeasure{Metric: metric, Value: uint64(gpu)})
		}
		return testcheck.Must(runrecord.NewResourceFitness(runrecord.ResourceFitness{
			Scope:    runrecord.ResourceScope{Surface: runrecord.SurfaceEvaluation, Workload: workload, Attempt: testcheck.Must(artifact.IdentifyBytes(artifact.KindRun, []byte("fixed-order pass")))(t)},
			Measures: measures,
		}))(t)
	}
	if limit, err := capper.SearchCap(pass(slice.Declaration.ID, runrecord.ResourceGPUNS, runrecord.ResourceWallNS)); err != nil || limit != gpu {
		t.Errorf("a measured fixed-order pass caps a search at %v (%v), want its GPU time %v", limit, err, gpu)
	}
	for name, receipt := range map[string]runrecord.ResourceFitness{
		"a pass on another slice":  pass(lineaged.Declaration.ID, runrecord.ResourceGPUNS, runrecord.ResourceWallNS),
		"a pass without GPU time":  pass(slice.Declaration.ID, runrecord.ResourceWallNS),
		"a pass without wall time": pass(slice.Declaration.ID, runrecord.ResourceGPUNS),
	} {
		if limit, err := capper.SearchCap(receipt); err == nil {
			t.Errorf("%s caps a search at %v", name, limit)
		}
	}
}

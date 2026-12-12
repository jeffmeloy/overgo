package evaluation

import (
	"errors"
	"slices"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/composition"
	"overgo/internal/englishnorm"
	"overgo/internal/jsonfile"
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
//   - missing permissions, inputs or usable splits decline by name and freeze nothing, as the real MOSS slice does today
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
		if err != nil {
			continue
		}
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

	// Readiness asks the owner's open question.
	if err := slice.Ready(); err == nil || !strings.Contains(err.Error(), inputs.Protocol.PrimaryEndpoint.Question) {
		t.Errorf("an undecided endpoint reads as ready: %v", err)
	}

	// Declines name what is missing and freeze nothing.
	unpermitted := inputs
	unpermitted.Sources = slices.Clone(inputs.Sources)
	unpermitted.Sources[0].Permit = artifact.ID{}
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
	real, err := FreezeMOSSControlSlice(UncertaintyRule{Statistic: "fixture", FewestFamilies: 1})
	var declined *ControlSliceDecline
	if !errors.As(err, &declined) || len(declined.Permissions) == 0 || len(declined.Inputs) == 0 || real.Declaration.ID.Valid() {
		t.Errorf("the MOSS slice froze %v with %v, and no source records a permit", real.Declaration.ID, err)
	}
}

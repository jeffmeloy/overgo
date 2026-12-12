package evaluation

import (
	"cmp"
	_ "embed"
	"encoding/binary"
	"encoding/hex"
	"errors"
	"fmt"
	"maps"
	"slices"
	"strings"
	"sync"

	"overgo/internal/artifact"
	"overgo/internal/composition"
	"overgo/internal/dataset"
	"overgo/internal/englishnorm"
	"overgo/internal/recipe"
	"overgo/internal/strictjson"
)

// The control slice freezes, before any bridge search explores, which cases a search may fit on, develop on and be
// compared on, and which stay sealed for the one audit (control-study/slice): the task, native MOSS and the Qwen3.5-4B
// control by their store identities, the terms of every source, the cases with their prompts, seeds, relation swaps
// and protected cases, the families they group into and the view each family belongs to, and the protocol a search is
// judged by. Its digest is what later steps bind to.
const (
	// ControlSliceMediaType is the media type a frozen slice is stored and digested under.
	ControlSliceMediaType = "application/vnd.overgo.control-slice+json"
	// ControlSliceSchema is the schema a slice declaration names; a declaration of another schema is not read.
	ControlSliceSchema = "overgo/control-slice/v1"
	// AuditReaderRefused is the slice's audit reader: declared, and refused. No view of the slice yields an audit
	// family's cases, and no flag opens them; the one audit reads its sealed families through its own step.
	AuditReaderRefused = "refused: the audit families are sealed until planokeys-pilot/audit reads them once"
	// ControlSliceTieBreak binds the order among candidates the uncertainty rule cannot separate to the one owner of
	// composite order (ScoreCompositeSelection): fit first, then more improved dimensions, then canonical identity.
	ControlSliceTieBreak = "composition.ScoreCompositeSelection"
	// ControlSliceRetention binds the retention margin to the one owner of a quality loss beyond chance
	// (evaluation.AdmitPreset): on the protected and relation-swap families, a candidate is refused when the grouped
	// sign tail finds a loss beyond chance, and no margin beyond that is declared.
	ControlSliceRetention = "evaluation.AdmitPreset: no loss beyond chance on protected and relation-swap families"
)

// SliceView names one of the four views a family is assigned to.
type SliceView string

const (
	viewFit         SliceView = "fit"
	viewDevelopment SliceView = "development"
	viewComparison  SliceView = "comparison"
	viewAudit       SliceView = "audit"
)

// sliceViews are the views in the order a family's digest indexes them; each takes the same share of the digests,
// so no proportion is chosen.
var sliceViews = [...]SliceView{viewFit, viewDevelopment, viewComparison, viewAudit}

// SearchView is a view a search may read. Only the fit, development and comparison views are values of it: the audit
// view cannot be named outside this package, so no caller can ask a slice for the audit families' cases.
type SearchView struct{ view SliceView }

var (
	// FitView is the view of the families a search fits its candidates on.
	FitView = SearchView{viewFit}
	// DevelopmentView is the view of the families a search chooses among its fitted candidates on.
	DevelopmentView = SearchView{viewDevelopment}
	// ComparisonView is the view of the fresh families two searches are compared on, read by neither while it searches.
	ComparisonView = SearchView{viewComparison}
)

// SliceModel is a model the slice binds: its store identity (the source digest), the recipe it runs by, the licence
// the store records with it, and the record that permits this local evaluation use of it.
type SliceModel struct {
	Model   artifact.ID `json:"model,omitzero"`
	Recipe  artifact.ID `json:"recipe,omitzero"`
	Licence artifact.ID `json:"licence,omitzero"`
	Permit  artifact.ID `json:"permit,omitzero"`
}

// CaseSource is a source of cases: its name, the digest of its content, the terms the store records for it, and the
// record that permits this local evaluation use of it.
type CaseSource struct {
	Name    string      `json:"name"`
	Content artifact.ID `json:"content,omitzero"`
	Licence artifact.ID `json:"licence,omitzero"`
	Permit  artifact.ID `json:"permit,omitzero"`
}

// SliceCase is one case: its name, its source and the source's own item it belongs to (cases of one item are
// related), the prompt and seed it is drawn with, the case whose spatial relation it reverses, and whether it is a
// protected rare case.
type SliceCase struct {
	Name      string `json:"name"`
	Source    string `json:"source"`
	Item      string `json:"item,omitempty"`
	Prompt    string `json:"prompt"`
	Seed      uint64 `json:"seed"`
	Swaps     string `json:"swaps,omitempty"`
	Protected bool   `json:"protected,omitempty"`
}

// OwnerDecision is a protocol field the owner decides: decided, or undecided with the question the owner must answer.
// The slice is not ready while any is undecided.
type OwnerDecision[T any] struct {
	Decided  *T     `json:"decided,omitempty"`
	Question string `json:"question,omitempty"`
}

// SearchBudget is what one search may spend, in one unit, charging capture, fits and evaluation alike.
type SearchBudget struct {
	Unit   string `json:"unit"`
	Amount uint64 `json:"amount"`
}

// UncertaintyRule is the rule a comparison on the slice is judged by, as its owner states it: the statistic, with
// families as its units, and the fewest families a view must hold for a gain to reach its pass mark.
type UncertaintyRule struct {
	Statistic      string `json:"statistic"`
	FewestFamilies int    `json:"fewest_families"`
}

// SliceProtocol is predeclared before any search: the candidate pool in its fixed order, the tie break, the budget,
// the primary endpoint, the uncertainty rule and the retention rule.
type SliceProtocol struct {
	Pool            []string                    `json:"pool"`
	TieBreak        string                      `json:"tie_break"`
	Budget          OwnerDecision[SearchBudget] `json:"budget"`
	PrimaryEndpoint OwnerDecision[string]       `json:"primary_endpoint"`
	Uncertainty     UncertaintyRule             `json:"uncertainty"`
	Retention       string                      `json:"retention"`
}

// ControlSliceInputs is what a slice is frozen from.
type ControlSliceInputs struct {
	Task     recipe.Task   `json:"task"`
	Native   SliceModel    `json:"native"`
	Control  SliceModel    `json:"control"`
	Kernels  artifact.ID   `json:"kernels,omitzero"`
	Sources  []CaseSource  `json:"sources"`
	Cases    []SliceCase   `json:"cases"`
	Protocol SliceProtocol `json:"protocol"`
}

// SliceFamily is one family of the declaration: its name (dataset.GroupRelated's), its view, and the digest of each of
// its cases. Only digests are declared, so the declaration binds an audit family's cases without holding them.
type SliceFamily struct {
	Family string        `json:"family"`
	View   SliceView     `json:"view"`
	Cases  []artifact.ID `json:"cases"`
}

// ControlSliceDeclaration is the frozen slice as one document, whose identity is the slice's digest.
type ControlSliceDeclaration struct {
	Version     uint16        `json:"version"`
	Task        recipe.Task   `json:"task"`
	Native      SliceModel    `json:"native"`
	Control     SliceModel    `json:"control"`
	Kernels     artifact.ID   `json:"kernels"`
	Sources     []CaseSource  `json:"sources"`
	Families    []SliceFamily `json:"families"`
	Protocol    SliceProtocol `json:"protocol"`
	AuditReader string        `json:"audit_reader"`
	ID          artifact.ID   `json:"-"`
}

// ControlSlice is a frozen slice: its declaration, and the cases of the views a search may read. The audit families'
// cases are not held at all.
type ControlSlice struct {
	Declaration ControlSliceDeclaration
	search      map[SliceView][]SliceCase
}

// ControlSliceDecline names why no slice was frozen: the permissions, inputs and splits that are missing. A decline
// freezes nothing; there is no partial slice.
type ControlSliceDecline struct {
	Permissions []string
	Inputs      []string
	Splits      []string
}

// Error names every missing permission, input and split, so one reading says all a freeze still needs.
func (decline *ControlSliceDecline) Error() string {
	var parts []string
	for _, part := range []struct {
		name    string
		reasons []string
	}{{"missing permissions", decline.Permissions}, {"missing inputs", decline.Inputs}, {"unusable splits", decline.Splits}} {
		if len(part.reasons) > 0 {
			parts = append(parts, part.name+": "+strings.Join(part.reasons, "; "))
		}
	}
	return "evaluation: control slice declined: " + strings.Join(parts, " | ")
}

func (decline *ControlSliceDecline) declined() bool {
	return len(decline.Permissions)+len(decline.Inputs)+len(decline.Splits) > 0
}

var controlSliceCodec = sync.OnceValue(func() artifact.DocumentCodec[ControlSliceDeclaration] {
	return artifact.JSONDocumentCodec(
		"control slice", artifact.KindProfile, ControlSliceMediaType, ControlSliceSchema,
		canonicalizeControlSlice,
		func(value ControlSliceDeclaration) artifact.ID { return value.ID },
		func(value *ControlSliceDeclaration, id artifact.ID) { value.ID = id },
	)
})

// mossControlSliceJSON is what the tree records today for the MOSS control slice: the store identities found for
// native MOSS and Qwen3.5-4B, the case sources an image task could be frozen from with the terms the store keeps for
// them, and the protocol with the owner's open decisions.
//
//go:embed moss_control_slice.json
var mossControlSliceJSON []byte

// FreezeMOSSControlSlice freezes the slice of the one authorized local MOSS task from what the tree records, judged by
// rule (the evaluation package's grouped gain rule). Until the owner records the permits, inputs and decisions it
// lacks, it declines and names each.
func FreezeMOSSControlSlice(rule UncertaintyRule) (ControlSlice, error) {
	var inputs ControlSliceInputs
	if err := strictjson.DecodeBytes(mossControlSliceJSON, &inputs); err != nil {
		return ControlSlice{}, fmt.Errorf("evaluation: moss control slice: %w", err)
	}
	inputs.Protocol.Uncertainty = rule
	return FreezeControlSlice(inputs)
}

// FreezeControlSlice freezes a slice: every source and both models must carry recorded terms and a permit, every input
// must be bound, related cases and duplicates group into families first (dataset.GroupRelated), and each whole family
// goes to the view its digest indexes. A slice whose views hold too few families for the uncertainty rule, or lack a
// protected or relation-swap family where retention is judged, declines.
func FreezeControlSlice(inputs ControlSliceInputs) (ControlSlice, error) {
	decline := &ControlSliceDecline{}
	for _, model := range []struct {
		role  string
		model SliceModel
	}{{"native", inputs.Native}, {"control", inputs.Control}} {
		decline.Permissions = append(decline.Permissions, permission(model.role, model.model.Licence, model.model.Permit)...)
		if model.model.Model.Kind() != artifact.KindModel {
			decline.Inputs = append(decline.Inputs, model.role+" model identity")
		}
		if model.model.Recipe.Kind() != artifact.KindRecipe {
			decline.Inputs = append(decline.Inputs, model.role+" recipe identity")
		}
	}
	sources := map[string]bool{}
	for _, source := range inputs.Sources {
		if source.Name == "" || sources[source.Name] || !source.Content.Valid() {
			decline.Inputs = append(decline.Inputs, fmt.Sprintf("source %q content digest or a name of its own", source.Name))
		}
		sources[source.Name] = true
		decline.Permissions = append(decline.Permissions, permission("source "+source.Name, source.Licence, source.Permit)...)
	}
	if inputs.Task != recipe.TaskImageGen {
		decline.Inputs = append(decline.Inputs, fmt.Sprintf("task %q is not %s", inputs.Task, recipe.TaskImageGen))
	}
	if !inputs.Kernels.Valid() {
		decline.Inputs = append(decline.Inputs, "kernels identity")
	}
	protocol := inputs.Protocol
	if len(protocol.Pool) == 0 || slices.Contains(protocol.Pool, "") || len(slices.Compact(slices.Sorted(slices.Values(protocol.Pool)))) != len(protocol.Pool) {
		decline.Inputs = append(decline.Inputs, "a candidate pool of distinct named candidates")
	}
	if protocol.TieBreak != ControlSliceTieBreak || protocol.Retention != ControlSliceRetention {
		decline.Inputs = append(decline.Inputs, "the tie break and retention rule bound to their owners")
	}
	if protocol.Uncertainty.Statistic == "" || protocol.Uncertainty.FewestFamilies <= 0 {
		decline.Inputs = append(decline.Inputs, "the uncertainty rule from its owner")
	}
	if !oneOf(protocol.Budget) || !oneOf(protocol.PrimaryEndpoint) {
		decline.Inputs = append(decline.Inputs, "each owner decision decided or undecided with its question, not both or neither")
	}
	decline.Inputs = append(decline.Inputs, caseInputs(inputs.Cases, sources)...)
	if decline.declined() {
		return ControlSlice{}, decline
	}
	families, err := groupCases(inputs.Cases)
	if err != nil {
		return ControlSlice{}, err
	}
	slice := ControlSlice{search: map[SliceView][]SliceCase{}}
	declaration := ControlSliceDeclaration{
		Task: inputs.Task, Native: inputs.Native, Control: inputs.Control, Kernels: inputs.Kernels,
		Sources: slices.Clone(inputs.Sources), Protocol: protocol, AuditReader: AuditReaderRefused,
	}
	type viewCount struct{ families, protected, swapped int }
	counts := map[SliceView]*viewCount{}
	for _, view := range sliceViews {
		counts[view] = &viewCount{}
	}
	for _, name := range slices.Sorted(maps.Keys(families)) {
		members := families[name]
		view, err := familyView(name)
		if err != nil {
			return ControlSlice{}, err
		}
		family := SliceFamily{Family: name, View: view}
		count := counts[view]
		count.families++
		protected, swapped := false, false
		for _, member := range members {
			digest, err := artifact.JSONID(artifact.KindEvidence, member)
			if err != nil {
				return ControlSlice{}, err
			}
			family.Cases = append(family.Cases, digest)
			protected, swapped = protected || member.Protected, swapped || member.Swaps != ""
			if view != viewAudit {
				slice.search[view] = append(slice.search[view], member)
			}
		}
		if protected {
			count.protected++
		}
		if swapped {
			count.swapped++
		}
		declaration.Families = append(declaration.Families, family)
	}
	for _, view := range sliceViews {
		count, fewest := counts[view], protocol.Uncertainty.FewestFamilies
		if view == viewFit {
			fewest = composition.MinimumSeamFolds
		}
		if count.families < fewest {
			decline.Splits = append(decline.Splits, fmt.Sprintf("the %s view holds %d families, fewer than the %d it needs", view, count.families, fewest))
		}
		if view != viewFit && (count.protected == 0 || count.swapped == 0) {
			decline.Splits = append(decline.Splits, fmt.Sprintf("the %s view holds %d protected and %d relation-swap families, and retention is judged on both", view, count.protected, count.swapped))
		}
	}
	if decline.declined() {
		return ControlSlice{}, decline
	}
	if slice.Declaration, err = controlSliceCodec().NewInitial(declaration); err != nil {
		return ControlSlice{}, err
	}
	return slice, nil
}

// Cases returns the cases of one view a search may read, in family then case order. No value of SearchView names the
// audit view, and the slice does not hold the audit families' cases.
func (slice ControlSlice) Cases(view SearchView) []SliceCase {
	return slices.Clone(slice.search[view.view])
}

// Ready says whether the owner has decided every protocol field; until then a search may not run on the slice, and
// the error asks each open question.
func (slice ControlSlice) Ready() error {
	var open []string
	protocol := slice.Declaration.Protocol
	for _, question := range []string{protocol.Budget.Question, protocol.PrimaryEndpoint.Question} {
		if question != "" {
			open = append(open, question)
		}
	}
	if len(open) > 0 {
		return fmt.Errorf("evaluation: control slice %s is not ready; undecided, owner's decision: %s", slice.Declaration.ID, strings.Join(open, " "))
	}
	return nil
}

// permission names what a party lacks: the terms the store records for it, and the record that permits this use.
func permission(party string, licence, permit artifact.ID) []string {
	switch {
	case !licence.Valid():
		return []string{party + ": no terms recorded"}
	case !permit.Valid():
		return []string{party + ": terms recorded (" + licence.String() + "), and no record permits this local evaluation"}
	}
	return nil
}

// oneOf says an owner decision is exactly one of decided and asked.
func oneOf[T any](decision OwnerDecision[T]) bool {
	return (decision.Decided == nil) != (decision.Question == "")
}

// caseInputs names what the cases lack: at least one, each named once from a declared source with a prompt, every
// relation swap reversed by the case it names, and at least one protected case and one relation swap.
func caseInputs(cases []SliceCase, sources map[string]bool) []string {
	var missing []string
	byName := map[string]SliceCase{}
	for _, item := range cases {
		if item.Name == "" || byName[item.Name].Name != "" || !sources[item.Source] || strings.TrimSpace(item.Prompt) == "" {
			missing = append(missing, fmt.Sprintf("case %q named once, from a declared source, with a prompt", item.Name))
		}
		byName[item.Name] = item
	}
	protected, swapped := false, false
	for _, item := range cases {
		protected = protected || item.Protected
		if item.Swaps == "" {
			continue
		}
		swapped = true
		if partner := byName[item.Swaps]; item.Swaps == item.Name || partner.Swaps != item.Name {
			missing = append(missing, fmt.Sprintf("case %q reverses %q, which does not reverse it", item.Name, item.Swaps))
		}
	}
	if len(cases) == 0 {
		missing = append(missing, "cases from an approved source")
	}
	if !protected {
		missing = append(missing, "protected rare cases")
	}
	if !swapped {
		missing = append(missing, "relation swaps (reversed spatial relations)")
	}
	return missing
}

// groupCases groups related cases and duplicates into families before any split: cases of one source item, cases
// whose prompts write the same words (englishnorm), and the two cases of a relation swap.
func groupCases(cases []SliceCase) (map[string][]SliceCase, error) {
	related := make([]dataset.RelatedRecord, len(cases))
	byName := make(map[string]SliceCase, len(cases))
	for at, item := range cases {
		keys := []string{"words:" + strings.Join(strings.Fields(englishnorm.Text(item.Prompt)), " ")}
		if item.Item != "" {
			keys = append(keys, "item:"+item.Source+"\x00"+item.Item)
		}
		if item.Swaps != "" {
			keys = append(keys, "swap:"+min(item.Name, item.Swaps)+"\x00"+max(item.Name, item.Swaps))
		}
		related[at], byName[item.Name] = dataset.RelatedRecord{ID: item.Name, Keys: keys}, item
	}
	records, err := dataset.GroupRelated(related)
	if err != nil {
		return nil, err
	}
	families := map[string][]SliceCase{}
	for _, record := range records {
		families[record.Group] = append(families[record.Group], byName[record.ID])
	}
	return families, nil
}

// familyView is the view a family's name indexes: its first eight digest bytes, taken modulo the views.
func familyView(family string) (SliceView, error) {
	digest, err := hex.DecodeString(family)
	if err != nil || len(digest) < binary.Size(uint64(0)) {
		return "", fmt.Errorf("evaluation: family %q is no digest", family)
	}
	return sliceViews[binary.BigEndian.Uint64(digest)%uint64(len(sliceViews))], nil
}

func canonicalizeControlSlice(value *ControlSliceDeclaration) error {
	if value == nil || value.Version != artifact.InitialDocumentVersion || value.AuditReader != AuditReaderRefused || len(value.Families) == 0 {
		return errors.New("evaluation: invalid control slice")
	}
	slices.SortFunc(value.Families, func(left, right SliceFamily) int { return cmp.Compare(left.Family, right.Family) })
	return nil
}

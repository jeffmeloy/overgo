package evaluation

import (
	"cmp"
	"crypto/sha1"
	_ "embed"
	"encoding/hex"
	"errors"
	"fmt"
	"maps"
	"slices"
	"strings"
	"sync"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/composition"
	"overgo/internal/dataset"
	"overgo/internal/englishnorm"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
	"overgo/internal/strictjson"
)

// The control slice freezes, before any bridge search explores, which cases a search may fit on, develop on and be
// compared on, and which stay sealed for the one audit (control-study/slice): the task, native MOSS and the Qwen3.5-4B
// control by their store identities, the terms and the owner's permit of every model and source, the cases with their
// prompts, seeds, relation swaps and protected cases, the families they group into and the view each family belongs
// to, and the protocol a search is judged by (control-study/bind). Its digest is what later steps bind to.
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
	// ControlSlicePermitUse is the one use the owner permits of the study's models and case source (decision
	// control-slice-permits): local, unpublished evaluation. A permit for any other use permits nothing here.
	ControlSlicePermitUse = "local unpublished evaluation in the control study"
	// ControlSlicePrimaryEndpoint is the endpoint that decides control-study/compare (decision
	// control-slice-primary-endpoint).
	ControlSlicePrimaryEndpoint = "GPU seconds to reach the fixed order's generated-image task quality on unseen families"
	// ControlSliceSecondaryEndpoint is the endpoint reported beside the primary one and deciding nothing.
	ControlSliceSecondaryEndpoint = "generated-image task quality reached at the fixed order's GPU seconds"
	// ControlSliceBudget is the one-pass cap rule (decision control-slice-budget), which ControlSlice.SearchCap applies
	// to a measured fixed-order pass.
	ControlSliceBudget = "each whole search, across all levels and the fixed order's included, is capped at the GPU seconds measured for one complete fixed-order pass on the slice, capture, fitting, failures and evaluation charged alike; CPU and wall seconds are recorded beside them"
	// ControlSliceAdvancement is how a search moves through the progression and when it stops, frozen before any
	// search: each level's target, the rule only development families steer, and the owner's keeping of promotion.
	ControlSliceAdvancement = "a search advances to the next level only when a candidate reaches the level's target, the fixed order's generated-image task quality on the level's development families, with retention intact; it stops when its GPU seconds across all levels reach the cap or no candidate reaches the level's target; only development families steer it, comparison families judge the frozen searches once, audit families stay sealed, and promotion and new scope stay with the owner"
)

// SliceModel is a model the slice binds: its store identity (the source digest), the recipe it runs by, the licence
// that applies to it, the lineage that carries that licence to it where the store records the licence on another
// model, and the owner's permit of this use of it.
type SliceModel struct {
	Model   artifact.ID   `json:"model,omitzero"`
	Recipe  artifact.ID   `json:"recipe,omitzero"`
	Licence artifact.ID   `json:"licence,omitzero"`
	Lineage *ModelLineage `json:"lineage,omitempty"`
	Permit  SlicePermit   `json:"permit,omitzero"`
}

// ModelLineage carries a licence to a model from the model whose store record depends on it (Holder), by digest
// alone: the architecture file and every weight file the model's own store records read, each one of the holder's
// components. A name never carries a licence; a lineage without its files carries none.
type ModelLineage struct {
	Holder  artifact.ID   `json:"holder"`
	Config  artifact.ID   `json:"config"`
	Weights []artifact.ID `json:"weights"`
}

// SlicePermit is the owner's permit of one model's or source's use: the answered decision, the plan commit that
// records its answer, and the use it permits, which is ControlSlicePermitUse or permits nothing here.
type SlicePermit struct {
	Decision string `json:"decision"`
	Commit   string `json:"commit"`
	Use      string `json:"use"`
}

// CaseSource is a source of cases: its name, the digest of its content, the question categories its content records,
// the terms the store records for it, and the owner's permit of this use of it.
type CaseSource struct {
	Revision   string      `json:"revision,omitempty"`
	Excluded   []string    `json:"excluded,omitempty"`
	Name       string      `json:"name"`
	Content    artifact.ID `json:"content,omitzero"`
	Categories []string    `json:"categories,omitempty"`
	Licence    artifact.ID `json:"licence,omitzero"`
	Permit     SlicePermit `json:"permit,omitzero"`
}

// SliceCase is one case: its name, its source and the source's own item it belongs to (cases of one item are
// related), the source's categories of the questions it is judged by, the prompt and seed it is drawn with, the case
// whose spatial relation it reverses, and whether it is a protected rare case.
type SliceCase struct {
	Name       string   `json:"name"`
	Source     string   `json:"source"`
	Item       string   `json:"item,omitempty"`
	Categories []string `json:"categories,omitempty"`
	Prompt     string   `json:"prompt"`
	Seed       uint64   `json:"seed"`
	Swaps      string   `json:"swaps,omitempty"`
	Protected  bool     `json:"protected,omitempty"`
}

// ProgressionLevel is one level of the progression, easier levels first: its name, and the question categories a case
// at it is judged on, one group a constraint: a case meets the level when each group holds one of its categories.
// Every category is one a source records; the levels name none of their own.
type ProgressionLevel struct {
	Name     string     `json:"name"`
	Requires [][]string `json:"requires"`
}

// UncertaintyRule is the rule a comparison on the slice is judged by, as its owner states it: the statistic, with
// families as its units, and the fewest families a view must hold for a gain to reach its pass mark.
type UncertaintyRule struct {
	Statistic      string `json:"statistic"`
	FewestFamilies int    `json:"fewest_families"`
}

// SliceProtocol is predeclared before any search: the candidate pool in its fixed order, the tie break, the one-pass
// cap rule, the primary and secondary endpoints, the progression with its advancement and stop rule, the native
// development results that confirm its levels grow harder, the uncertainty rule and the retention rule.
type SliceProtocol struct {
	Pool              []string           `json:"pool"`
	TieBreak          string             `json:"tie_break"`
	Budget            string             `json:"budget"`
	PrimaryEndpoint   string             `json:"primary_endpoint"`
	SecondaryEndpoint string             `json:"secondary_endpoint"`
	Progression       []ProgressionLevel `json:"progression"`
	Advancement       string             `json:"advancement"`
	NativeDevelopment artifact.ID        `json:"native_development,omitzero"`
	Uncertainty       UncertaintyRule    `json:"uncertainty"`
	Retention         string             `json:"retention"`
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
	Family string                `json:"family"`
	View   composition.SliceView `json:"view"`
	Cases  []artifact.ID         `json:"cases"`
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
	search      map[composition.SearchView][]SliceCase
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

// mossControlSliceJSON is what the tree records for the MOSS control slice: native MOSS-Image-SFT and the serving
// Qwen3.5-4B by model and recipe digest, each with the licence the store records for its weights (the Qwen's through
// the digest lineage of its store records) and the owner's permit, the kernels, TIFA v1.0 by content digest with the
// owner's permit, and the protocol as the owner decided it.
//
//go:embed moss_control_slice.json
var mossControlSliceJSON []byte

// FreezeMOSSControlSlice freezes the slice of the one authorized local MOSS task from what the tree records, judged by
// rule (the evaluation package's grouped gain rule). While a permit, a source's terms or an input is missing, it
// declines and names each.
func FreezeMOSSControlSlice(rule UncertaintyRule) (ControlSlice, error) {
	var inputs ControlSliceInputs
	if err := strictjson.DecodeBytes(mossControlSliceJSON, &inputs); err != nil {
		return ControlSlice{}, fmt.Errorf("evaluation: moss control slice: %w", err)
	}
	inputs.Protocol.Uncertainty = rule
	return FreezeControlSlice(inputs)
}

// checkControlInputs verifies the predeclared study before a native draw or final freeze.
func checkControlInputs(inputs ControlSliceInputs, requireResults bool) *ControlSliceDecline {
	decline := &ControlSliceDecline{}
	for _, model := range []struct {
		role  string
		model SliceModel
	}{{"native", inputs.Native}, {"control", inputs.Control}} {
		decline.Permissions = append(decline.Permissions, permission(model.role, model.model.Licence, model.model.Permit)...)
		if lineage := model.model.Lineage; lineage != nil && !lineage.carries(model.model.Model) {
			decline.Permissions = append(decline.Permissions, model.role+": a licence recorded on another model, with no digest lineage to it")
		}
		if model.model.Model.Kind() != artifact.KindModel {
			decline.Inputs = append(decline.Inputs, model.role+" model identity")
		}
		if model.model.Recipe.Kind() != artifact.KindRecipe {
			decline.Inputs = append(decline.Inputs, model.role+" recipe identity")
		}
	}
	sources, categories := map[string]bool{}, map[string][]string{}
	for _, source := range inputs.Sources {
		if source.Name == "" || sources[source.Name] || !source.Content.Valid() {
			decline.Inputs = append(decline.Inputs, fmt.Sprintf("source %q content digest or a name of its own", source.Name))
		}
		sources[source.Name], categories[source.Name] = true, source.Categories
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
	if protocol.Budget != ControlSliceBudget || protocol.PrimaryEndpoint != ControlSlicePrimaryEndpoint || protocol.SecondaryEndpoint != ControlSliceSecondaryEndpoint || protocol.Advancement != ControlSliceAdvancement {
		decline.Inputs = append(decline.Inputs, "the endpoints, the one-pass cap and the advancement rule as the owner decided them")
	}
	decline.Inputs = append(decline.Inputs, progressionInputs(protocol.Progression, slices.Concat(slices.Collect(maps.Values(categories))...))...)
	if requireResults && protocol.NativeDevelopment.Kind() != artifact.KindEvaluation {
		decline.Inputs = append(decline.Inputs, "native MOSS's judged development results by level, which confirm each level is harder than the one before and merge levels they cannot tell apart")
	}
	decline.Inputs = append(decline.Inputs, caseInputs(inputs.Cases, categories)...)
	return decline
}

// FreezeControlSlice freezes a slice: every source and both models must carry recorded terms and the owner's permit
// of local unpublished evaluation, a licence recorded on another model must reach a model through its digest lineage,
// the protocol must state the owner's endpoints and cap rule, every input must be bound, related cases and duplicates
// group into families first (dataset.GroupRelated), and each whole family goes to the view its digest indexes. A slice
// whose views hold too few families for the uncertainty rule, or lack a protected or relation-swap family where
// retention is judged, declines.
func FreezeControlSlice(inputs ControlSliceInputs) (ControlSlice, error) {
	decline := checkControlInputs(inputs, true)
	protocol := inputs.Protocol
	if decline.declined() {
		return ControlSlice{}, decline
	}
	families, err := groupCases(inputs.Cases)
	if err != nil {
		return ControlSlice{}, err
	}
	slice := ControlSlice{search: map[composition.SearchView][]SliceCase{}}
	declaration := ControlSliceDeclaration{
		Task: inputs.Task, Native: inputs.Native, Control: inputs.Control, Kernels: inputs.Kernels,
		Sources: slices.Clone(inputs.Sources), Protocol: protocol, AuditReader: AuditReaderRefused,
	}

	counts := map[composition.SliceView]*viewCount{}
	for _, view := range composition.SliceViews() {
		counts[view] = &viewCount{}
	}
	for _, name := range slices.Sorted(maps.Keys(families)) {
		members := families[name]
		partition, err := dataset.FamilyView(name)
		if err != nil {
			return ControlSlice{}, err
		}
		view := composition.SliceView(partition)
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
			if search, searchable := view.Search(); searchable {
				slice.search[search] = append(slice.search[search], member)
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
	decline.checkCounts(counts, protocol.Uncertainty)
	if decline.declined() {
		return ControlSlice{}, decline
	}
	if slice.Declaration, err = controlSliceCodec().NewInitial(declaration); err != nil {
		return ControlSlice{}, err
	}
	return slice, nil
}

type viewCount struct{ families, protected, swapped int }

func (decline *ControlSliceDecline) checkCounts(counts map[composition.SliceView]*viewCount, rule UncertaintyRule) {
	for _, view := range composition.SliceViews() {
		count, fewest := counts[view], rule.FewestFamilies
		search, _ := view.Search()
		if search == composition.FitView {
			fewest = composition.MinimumSeamFolds
		}
		if count.families < fewest {
			decline.Splits = append(decline.Splits, fmt.Sprintf("the %s view holds %d families, fewer than the %d it needs", view, count.families, fewest))
		}
		if search != composition.FitView && (count.protected == 0 || count.swapped == 0) {
			decline.Splits = append(decline.Splits, fmt.Sprintf("the %s view holds %d protected and %d relation-swap families, and retention is judged on both", view, count.protected, count.swapped))
		}
	}
}

// Cases returns the cases of one view a search may read, in family then case order. No value of
// composition.SearchView names the audit view, and the slice does not hold the audit families' cases.
func (slice ControlSlice) Cases(view composition.SearchView) []SliceCase {
	return slices.Clone(slice.search[view])
}

// SearchCap is the GPU time one whole search on the slice may spend across all levels (ControlSliceBudget): the GPU
// time pass measured, pass being the resource record of one complete fixed-order pass on this slice, its workload the
// slice's digest. A live comparison starts only from such a receipt: a pass measured on another workload, or without
// its GPU or wall time, yields no cap.
func (slice ControlSlice) SearchCap(pass runrecord.ResourceFitness) (time.Duration, error) {
	if err := pass.Validate(); err != nil {
		return 0, fmt.Errorf("evaluation: control slice fixed-order pass: %w", err)
	}
	if !slice.Declaration.ID.Valid() || pass.Scope.Workload != slice.Declaration.ID {
		return 0, fmt.Errorf("evaluation: the fixed-order pass %s was measured on %s, not on the control slice %s", pass.Scope.Attempt, pass.Scope.Workload, slice.Declaration.ID)
	}
	gpu, measured := pass.Measure(runrecord.ResourceGPUNS)
	if _, walled := pass.Measure(runrecord.ResourceWallNS); !measured || gpu == 0 || !walled {
		return 0, fmt.Errorf("evaluation: the fixed-order pass %s records no GPU time or no wall time, and the cap is the GPU time one measured pass spent", pass.Scope.Attempt)
	}
	return time.Duration(gpu), nil
}

// permission names what a party lacks: the terms recorded for it, and the owner's permit of this use.
func permission(party string, licence artifact.ID, permit SlicePermit) []string {
	switch {
	case !licence.Valid():
		return []string{party + ": no terms recorded"}
	case !permit.grants():
		return []string{party + ": terms recorded (" + licence.String() + "), and no owner decision permits " + ControlSlicePermitUse}
	}
	return nil
}

// grants says the permit names an answered decision, the plan commit recording it, and the one permitted use.
func (permit SlicePermit) grants() bool {
	commit, err := hex.DecodeString(permit.Commit)
	return permit.Decision != "" && err == nil && len(commit) == sha1.Size && permit.Use == ControlSlicePermitUse
}

// carries says the lineage reaches model from another model by an architecture file and at least one weight file.
func (lineage ModelLineage) carries(model artifact.ID) bool {
	return lineage.Holder.Kind() == artifact.KindModel && lineage.Holder != model && lineage.Config.Kind() == artifact.KindFile &&
		len(lineage.Weights) > 0 && !slices.ContainsFunc(lineage.Weights, func(weights artifact.ID) bool { return weights.Kind() != artifact.KindTensorSet })
}

// progressionInputs names what the progression lacks: at least one level, each named once and distinct, each of its
// constraints a non-empty group of categories some source records.
func progressionInputs(levels []ProgressionLevel, recorded []string) []string {
	var missing []string
	if len(levels) == 0 {
		missing = append(missing, "a progression of levels from the sources' recorded question categories")
	}
	seen := map[string]bool{}
	for _, level := range levels {
		requires := fmt.Sprint(level.Requires)
		if level.Name == "" || seen[level.Name] || seen[requires] || len(level.Requires) == 0 || slices.ContainsFunc(level.Requires, func(group []string) bool {
			return len(group) == 0 || slices.ContainsFunc(group, func(category string) bool { return !slices.Contains(recorded, category) })
		}) {
			missing = append(missing, fmt.Sprintf("level %q named once, its constraints its own and each a group of categories a source records", level.Name))
		}
		seen[level.Name], seen[requires] = true, true
	}
	return missing
}

// caseInputs names what the cases lack: at least one, each named once from a declared source with a prompt and only
// categories its source records, every relation swap reversed by the case it names, and at least one protected case
// and one relation swap.
func caseInputs(cases []SliceCase, categories map[string][]string) []string {
	var missing []string
	byName := map[string]SliceCase{}
	for _, item := range cases {
		recorded, declared := categories[item.Source]
		if item.Name == "" || byName[item.Name].Name != "" || !declared || strings.TrimSpace(item.Prompt) == "" ||
			slices.ContainsFunc(item.Categories, func(category string) bool { return !slices.Contains(recorded, category) }) {
			missing = append(missing, fmt.Sprintf("case %q named once, from a declared source, with a prompt and its source's categories", item.Name))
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

func canonicalizeControlSlice(value *ControlSliceDeclaration) error {
	if value == nil || value.Version != artifact.InitialDocumentVersion || value.AuditReader != AuditReaderRefused || len(value.Families) == 0 {
		return errors.New("evaluation: invalid control slice")
	}
	slices.SortFunc(value.Families, func(left, right SliceFamily) int { return cmp.Compare(left.Family, right.Family) })
	return nil
}

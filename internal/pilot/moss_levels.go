package pilot

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"reflect"
	"slices"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/evaluation"
	"overgo/internal/modelrecipe"
	"overgo/internal/overgodb"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
	"overgo/internal/tensorstats"
)

// MOSSDifficulty counts draws satisfying each constraint and groups differences by object pair.
// The photo question is always yes. This measures these questions, not general image quality.
type MOSSDifficulty struct {
	Families       int     `json:"families"`
	Draws          int     `json:"draws"`
	Photo          int     `json:"photo"`
	Spatial        int     `json:"spatial"`
	Both           int     `json:"both"`
	PhotoToSpatial float64 `json:"photo_to_spatial"`
	SpatialToBoth  float64 `json:"spatial_to_both"`
}

// Difficulty scores both questions on each draw exactly once, keeping both directions in one unit.
func (p MOSSDevelopment) Difficulty(cases []evaluation.GeneratedAnswerCase, right map[string]bool) (MOSSDifficulty, error) {
	if len(cases) != 2*len(p.Draws) || len(right) != len(cases) {
		return MOSSDifficulty{}, errors.New("evaluation: native panel needs every question exactly once")
	}
	type scores struct{ photo, spatial, both int64 }
	groups := map[string]scores{}
	seen := map[string]bool{}
	result := MOSSDifficulty{Draws: len(p.Draws)}
	for at, d := range p.Draws {
		if d.Family == "" || seen[d.Item.ID] || at%2 == 1 && (p.Draws[at-1].Family != d.Family || p.Draws[at-1].Seed != d.Seed) {
			return MOSSDifficulty{}, errors.New("evaluation: native control directions do not pair")
		}
		seen[d.Item.ID] = true
		a, b := cases[2*at], cases[2*at+1]
		photo, ok := right[a.Name]
		spatial, found := right[b.Name]
		if !ok || !found || a.Group != d.Item.ID || b.Group != d.Item.ID || a.Name == b.Name {
			return MOSSDifficulty{}, fmt.Errorf("evaluation: incomplete native answers for %s", d.Item.ID)
		}
		group := groups[d.Family]
		if photo {
			group.photo++
			result.Photo++
		}
		if spatial {
			group.spatial++
			result.Spatial++
		}
		if photo && spatial {
			group.both++
			result.Both++
		}
		groups[d.Family] = group
	}
	result.Families = len(groups)
	if result.Families < evaluation.GroupedGainRule().FewestFamilies || result.Draws != 2*result.Families {
		return MOSSDifficulty{}, errors.New("evaluation: insufficient independent native pairs")
	}
	var first, second []int64
	for _, g := range groups {
		first = append(first, g.photo-g.spatial)
		second = append(second, g.spatial-g.both)
	}
	result.PhotoToSpatial = tensorstats.GroupedSignTail(first)
	result.SpatialToBoth = tensorstats.GroupedSignTail(second)
	return result, nil
}

// Progression tests the predeclared boundaries in order and stops at the first unsupported split.
// A merged block keeps its joint objective. No subsequent test can rescue a failed split.
func (d MOSSDifficulty) Progression(levels []ProgressionLevel) ([]ProgressionLevel, error) {
	if len(levels) != 3 || d.Families < evaluation.GroupedGainRule().FewestFamilies || d.Draws != 2*d.Families {
		return nil, errors.New("evaluation: incomplete MOSS progression")
	}
	kept := []ProgressionLevel{}
	// The gain of the easier objective over the harder one uses the
	// same grouped decision as a preset gain over its reference.
	if (evaluation.PresetVerdict{Tail: d.PhotoToSpatial}).Gained() {
		kept = append(kept, levels[0])
		if (evaluation.PresetVerdict{Tail: d.SpatialToBoth}).Gained() {
			kept = append(kept, levels[1])
		}
	}
	return append(kept, levels[2]), nil
}

// MOSSReceipt binds rendered evidence to the exact native evaluation and hardware that produced it.
type MOSSReceipt struct {
	Panel       artifact.ID             `json:"panel"`
	Evaluation  artifact.ID             `json:"evaluation"`
	Evidence    artifact.ID             `json:"evidence"`
	Build       string                  `json:"build"`
	Environment artifact.ID             `json:"environment"`
	Judge       evaluation.MediaRuntime `json:"judge"`
	Producers   []artifact.ID           `json:"producers"`
}

var mossReceiptContract = artifact.DocumentContract{Kind: artifact.KindEvidence, MediaType: artifact.JSONMediaType, Schema: "overgo/moss-development/v1"}

// RecordMOSSDevelopment publishes only a complete replayable native reading. No alias moves.
func RecordMOSSDevelopment(ctx context.Context, store *overgodb.Store, panel MOSSDevelopment, receipt MOSSReceipt) (artifact.ID, MOSSDifficulty, error) {
	var err error
	receipt.Evidence, err = recordEvidence(ctx, store, receipt.Evaluation, receipt.Evidence)
	if err != nil {
		return artifact.ID{}, MOSSDifficulty{}, err
	}
	difficulty, err := receipt.confirm(ctx, store, panel)
	if err != nil {
		return artifact.ID{}, MOSSDifficulty{}, err
	}
	content, err := artifact.JSONContent(mossReceiptContract, receipt)
	if err != nil {
		return artifact.ID{}, MOSSDifficulty{}, err
	}
	id := content.Descriptor.ID
	parents := append([]artifact.ID{receipt.Evaluation, receipt.Evidence, receipt.Environment, receipt.Judge.Model, receipt.Judge.Recipe, receipt.Judge.Projection}, receipt.Producers...)
	_, err = artifact.Publish(ctx, store, artifact.Batch{Key: "evaluation/moss-development/" + id.String(), Contents: []artifact.Content{content}, Lineage: artifact.DependencyLineage(id, parents...)})
	if err != nil {
		return artifact.ID{}, MOSSDifficulty{}, err
	}
	return id, difficulty, nil
}

// confirm reconstructs the compiled question suite from the approved source and the plan's ordered media.
// Matching just the case names would admit different answers, seeds or a permutation of the pictures.
func (r MOSSReceipt) confirm(ctx context.Context, store *overgodb.Store, p MOSSDevelopment) (MOSSDifficulty, error) {
	if r.Panel != p.ID || !r.Panel.Valid() || r.Judge.Model == p.Native.Model || r.Judge.Model == p.inputs.Control.Model || r.Judge.Projection.Kind() != artifact.KindRecipe || len(r.Producers) != len(p.Draws) {
		return MOSSDifficulty{}, errors.New("evaluation: incompatible native panel, producers or judge")
	}
	if _, err := runrecord.RequireEnvironment(ctx, store, r.Environment); err != nil {
		return MOSSDifficulty{}, err
	}
	for _, binding := range []struct {
		model, active artifact.ID
		task          recipe.Task
	}{{p.Native.Model, p.Native.Recipe, recipe.TaskImageGen}, {r.Judge.Model, r.Judge.Recipe, recipe.TaskInference}, {r.Judge.Model, r.Judge.Projection, recipe.TaskProjection}} {
		active, state, err := modelrecipe.ReadModelState(ctx, store, binding.model, binding.task)
		if err != nil || state.Verification != modelrecipe.StateVerified || active.Definition.ID != binding.active {
			return MOSSDifficulty{}, errors.Join(err, fmt.Errorf("evaluation: %s is not current for %s", binding.active, binding.task))
		}
	}
	record, err := runrecord.RequireEvaluation(ctx, store, r.Evaluation)
	if err != nil || record.Recipe != p.Native.Recipe || record.Verification != string(modelrecipe.StateVerified) {
		return MOSSDifficulty{}, errors.Join(err, errors.New("evaluation: unverified native evaluation"))
	}
	evidence, err := evaluation.RequireEvaluationEvidence(ctx, store, r.Evidence)
	if err != nil {
		return MOSSDifficulty{}, err
	}
	if evidence.Evaluation != r.Evaluation || evidence.CodeCommit != r.Build {
		return MOSSDifficulty{}, errors.New("evaluation: native evaluation run differs from render")
	}
	plan, err := evaluation.LoadEvidencePlan(ctx, store, evidence.Plan)
	if err != nil {
		return MOSSDifficulty{}, err
	}
	body := plan.Bindings()
	if body.Media == nil || len(body.Media) != 2*len(p.Draws) {
		return MOSSDifficulty{}, errors.New("evaluation: native evaluation plan differs from render")
	}
	policy, err := evaluation.ReadExecutionPolicy(ctx, store, body.Execution)
	if err != nil || policy.Prompting != evaluation.PromptingChatTemplate {
		return MOSSDifficulty{}, errors.Join(err, errors.New("evaluation: changed native judge prompting"))
	}
	var items []evaluation.TIFAItem
	refs := map[string]string{}
	var settings map[string]any
	for at, d := range p.Draws {
		input := body.Media[2*at]
		if input != body.Media[2*at+1] || input.Runtime != r.Judge || input.Producer != r.Producers[at] || input.Decode.Format != "image" {
			return MOSSDifficulty{}, errors.New("evaluation: changed native picture or judge")
		}
		produced, err := runrecord.RequireRun(ctx, store, input.Producer)
		if err != nil {
			return MOSSDifficulty{}, err
		}
		if produced.Outcome != runrecord.OutcomeSucceeded || produced.Recipe != p.Native.Recipe || !slices.Contains(produced.Inputs, input.Request) || !slices.Contains(produced.Outputs, input.Content) {
			return MOSSDifficulty{}, errors.New("evaluation: unbound native draw")
		}
		content, err := evaluation.RequireContent(ctx, store, input.Request)
		if err != nil {
			return MOSSDifficulty{}, err
		}
		var request map[string]any
		if err := json.Unmarshal(content.Data, &request); err != nil {
			return MOSSDifficulty{}, err
		}
		if request["prompt"] != d.Item.Caption || request["seed"] != float64(d.Seed) {
			return MOSSDifficulty{}, fmt.Errorf("evaluation: changed native caption or seed for %s", d.Item.ID)
		}
		delete(request, "prompt")
		delete(request, "seed")
		if settings == nil {
			settings = request
		}
		if !reflect.DeepEqual(settings, request) {
			return MOSSDifficulty{}, errors.New("evaluation: native drawing settings changed")
		}
		ref, err := input.Reference()
		if err != nil {
			return MOSSDifficulty{}, err
		}
		refs[d.Item.ID] = ref
		items = append(items, d.Item)
	}
	judge, err := artifact.JSONID(artifact.KindProfile, r.Judge)
	if err != nil {
		return MOSSDifficulty{}, err
	}
	suite, err := evaluation.BuildTIFAQuestions(items, refs, judge.String())
	if err != nil {
		return MOSSDifficulty{}, err
	}
	compiled, err := evaluation.CompileGeneratedAnswer(suite)
	if err != nil || !plan.MatchesGeneratedAnswer(compiled) {
		return MOSSDifficulty{}, errors.Join(err, errors.New("evaluation: native judged questions, choices or answers changed"))
	}
	outcomes, err := evaluation.CaseOutcomes(ctx, store, r.Evaluation)
	if err != nil {
		return MOSSDifficulty{}, err
	}
	return p.Difficulty(suite.Cases, outcomes)
}

// FreezeMOSSControlSlice replays the pinned native reading and seals every view before search.
func FreezeMOSSControlSlice(ctx context.Context, store *overgodb.Store, roots dataroot.Roots) (ControlSlice, MOSSDifficulty, error) {
	panel, err := nativeDevelopment(roots)
	if err != nil {
		return ControlSlice{}, MOSSDifficulty{}, err
	}
	return panel.freeze(ctx, store)
}

func nativeDevelopment(roots dataroot.Roots) (MOSSDevelopment, error) {
	return loadMOSSDevelopment(roots.Dataset("tifa_v1.0", "tifa_v1.0_question_answers.json"), roots)
}

func (p MOSSDevelopment) freeze(ctx context.Context, store *overgodb.Store) (ControlSlice, MOSSDifficulty, error) {
	in := p.inputs
	r, err := artifact.RequireJSON[MOSSReceipt](ctx, store, mossReceiptContract, in.Protocol.NativeReceipt)
	if err != nil {
		return ControlSlice{}, MOSSDifficulty{}, err
	}
	if r.Evaluation != in.Protocol.NativeDevelopment {
		return ControlSlice{}, MOSSDifficulty{}, errors.New("evaluation: wrong native evaluation")
	}
	result, err := r.confirm(ctx, store, p)
	if err != nil {
		return ControlSlice{}, MOSSDifficulty{}, err
	}
	in.Protocol.Progression, err = result.Progression(in.Protocol.Progression)
	if err != nil {
		return ControlSlice{}, MOSSDifficulty{}, err
	}
	frozen, err := FreezeControlSlice(in)
	return frozen, result, err
}

func recordEvidence(ctx context.Context, store artifact.Reader, record, evidence artifact.ID) (artifact.ID, error) {
	edges, err := store.Children(ctx, record)
	if err != nil {
		return artifact.ID{}, err
	}
	for _, edge := range edges {
		entry, found, err := store.Artifact(ctx, edge.Child)
		if err != nil {
			return artifact.ID{}, err
		}
		if found && entry.Schema == evaluation.EvaluationEvidenceSchema {
			if evidence.Valid() && evidence != edge.Child {
				return artifact.ID{}, errors.New("evaluation: ambiguous evaluation evidence")
			}
			evidence = edge.Child
		}
	}

	if !evidence.Valid() {
		return artifact.ID{}, errors.New("evaluation: missing evaluation evidence")
	}
	return evidence, nil
}

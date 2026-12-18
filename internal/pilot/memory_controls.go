package pilot

import (
	"context"
	"errors"
	"strings"

	"overgo/internal/artifact"
	"overgo/internal/curation"
	"overgo/internal/dataset"
	"overgo/internal/evaluation"
	"overgo/internal/modelrecipe"
	"overgo/internal/overgodb"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
)

var memoryProfileContract = artifact.DocumentContract{Kind: artifact.KindProfile, MediaType: artifact.JSONMediaType, Schema: "overgo/memory-controls/v2"}

type memoryProfile struct {
	TargetModel      artifact.ID                `json:"target_model"`
	TargetRecipe     artifact.ID                `json:"target_recipe"`
	DonorRecipe      artifact.ID                `json:"donor_recipe"`
	TargetDefinition artifact.ID                `json:"target_definition"`
	DonorDefinition  artifact.ID                `json:"donor_definition"`
	Environment      artifact.ID                `json:"environment"`
	Execution        evaluation.ExecutionPolicy `json:"execution"`
	Handoff          artifact.ID                `json:"handoff"`
	Retrieval        artifact.ID                `json:"retrieval"`
	Controls         artifact.ID                `json:"controls"`
	Build            string                     `json:"build"`
	Gallery          RetrievalCost              `json:"gallery"`
	Selected         []int                      `json:"selected"`
	Cases            map[string]string          `json:"cases"`
}

type qualifiedRetrieval struct {
	environment artifact.ID
	controls    curation.ContextPanel
	selected    []int
	cost        RetrievalCost
	run         artifact.ID
}

// memoryControls shares an answer only within a family and only for an
// identical request and target. Rotate documents by one in membership
// order for the unrelated control. A tie supplies no document.
func (q QualifiedRelease) memoryControls(panel curation.ContextPanel, selected []int, cost RetrievalCost, build string, target recipe.Definition) (evaluation.GeneratedAnswerSuite, artifact.Content, error) {
	var empty evaluation.GeneratedAnswerSuite
	donor := q.slice.Declaration.Control
	definition, ok := target.PrimaryDependency(recipe.DependencyDefinition)
	if !ok || definition.Kind() != artifact.KindModelDefinition || target.Task != recipe.TaskInference || target.Model.Kind() != artifact.KindModel ||
		donor.Model.Kind() != artifact.KindModel || target.Model == donor.Model || target.ID.Kind() != artifact.KindRecipe || donor.Recipe.Kind() != artifact.KindRecipe || target.ID == donor.Recipe ||
		q.donor.Kind() != artifact.KindModelDefinition || q.donor == definition || q.gallery.environment.Kind() != artifact.KindEvidence {
		return empty, artifact.Content{}, errors.New("evaluation: incomplete or identical memory models")
	}
	if build == "" || cost.Elapsed <= 0 || cost.Calls < 0 || cost.Reused < 0 || len(selected) != len(panel.Cases) || len(selected) < 2 ||
		q.Handoff.Receipt.Kind() != artifact.KindEvidence || q.Handoff.Retrieval.Kind() != artifact.KindRun {
		return empty, artifact.Content{}, errors.New("evaluation: incomplete memory controls")
	}
	raw, err := ContextSuite(panel, "greedy")
	if err != nil {
		return empty, artifact.Content{}, err
	}
	suite := raw.(evaluation.GeneratedAnswerSuite)
	type request struct{ family, prompt, answer string }
	seen := make(map[request]string)
	cases := make(map[string]string)
	for _, c := range suite.Cases {
		cases[c.Name] = c.Name
		seen[request{c.Group, c.Prompt, c.Answers[0]}] = c.Name
	}
	for i, c := range panel.Cases {
		if selected[i] < -1 || selected[i] >= len(panel.Cases) {
			return empty, artifact.Content{}, errors.New("evaluation: invalid retrieved document")
		}
		base := c.Family + "/"
		add := func(role string, doc int) {
			prompt := c.Question
			if doc >= 0 {
				prompt = panel.Cases[doc].Original.Context + "\n\n" + prompt
			}
			name := base + role
			key := request{c.Family, prompt, c.Original.Answer}
			if existing, ok := seen[key]; ok {
				cases[name] = existing
				return
			}
			suite.Cases = append(suite.Cases, evaluation.GeneratedAnswerCase{Name: name, Group: c.Family, Prompt: prompt, MaxTokens: len(c.Original.Answer) + 1, Answers: []string{c.Original.Answer}})
			cases[name] = name
			seen[key] = name
		}
		add("native", -1)
		add("shuffled", (i+1)%len(panel.Cases))
		add("retrieved", selected[i])
	}
	// Gallery covers the whole text and image run. It cannot be divided
	// into per-question latency or charged again when a request is shared.
	profile, err := artifact.JSONContent(memoryProfileContract, memoryProfile{
		TargetModel: target.Model, TargetRecipe: target.ID, DonorRecipe: donor.Recipe, TargetDefinition: definition, DonorDefinition: q.donor,
		Environment: q.gallery.environment, Execution: releasedTextPolicy(),
		Handoff: q.Handoff.Receipt, Retrieval: q.Handoff.Retrieval, Controls: panel.ID, Build: build, Gallery: cost, Selected: selected, Cases: cases,
	})
	if err != nil {
		return empty, artifact.Content{}, err
	}
	suite.Schema = memoryProfileContract.Schema
	suite.Source = profile.Descriptor.ID.String()
	_, err = evaluation.CompileGeneratedAnswer(suite)
	return suite, profile, err
}

// prepareMemoryControls reconstructs the same two verified producers before
// generation and scoring. QualifyMixedRelease has already checked the donor.
func (q QualifiedRelease) prepareMemoryControls(ctx context.Context, store artifact.Reader, build string, targetModel, targetRecipe artifact.ID) (evaluation.GeneratedAnswerSuite, artifact.Content, error) {
	current, err := dataset.CurrentHandoff(ctx, store)
	g := q.gallery
	if err != nil || current == nil || *current != q.Handoff || current.Retrieval != g.run {
		return evaluation.GeneratedAnswerSuite{}, artifact.Content{}, errors.Join(err, errors.New("evaluation: memory controls require the current retrieval run"))
	}
	active, state, err := modelrecipe.ReadModelState(ctx, store, targetModel, recipe.TaskInference)
	if err != nil || state.Verification != modelrecipe.StateVerified || active.Definition.ID != targetRecipe || active.Definition.Model != targetModel {
		return evaluation.GeneratedAnswerSuite{}, artifact.Content{}, errors.Join(err, errors.New("evaluation: target is not the verified recipe"))
	}
	return q.memoryControls(g.controls, g.selected, g.cost, build, active.Definition)
}

// MemoryControls freezes both recipes and the released development requests
// against the verified gallery without running either model.
func (q QualifiedRelease) MemoryControls(ctx context.Context, store artifact.Repository, build string, targetModel, targetRecipe artifact.ID) (evaluation.GeneratedAnswerSuite, error) {
	suite, profile, err := q.prepareMemoryControls(ctx, store, build, targetModel, targetRecipe)
	if err != nil {
		return evaluation.GeneratedAnswerSuite{}, err
	}
	id := profile.Descriptor.ID
	_, err = artifact.Publish(ctx, store, artifact.Batch{Key: "evaluation/memory-controls/" + id.String(), Contents: []artifact.Content{profile}, Lineage: artifact.DependencyLineage(id, q.Handoff.Receipt, q.Handoff.Retrieval, targetRecipe, q.slice.Declaration.Control.Recipe, q.gallery.environment)})
	return suite, err
}

// memoryScores rechecks the generated answers before expanding the aliases.
// The pooled metric and token charges cover unique requests only.
func memoryScores(suite evaluation.GeneratedAnswerSuite, report evaluation.GeneratedAnswerReport, names map[string]string) (map[string]int, int, int, error) {
	if len(report.Observations) != len(suite.Cases) || len(suite.Cases) == 0 {
		return nil, 0, 0, errors.New("evaluation: missing memory answers")
	}
	var prompt, generated, correct int
	answers := map[string]evaluation.GeneratedAnswerObservation{}
	families := map[string]bool{}
	for i, c := range suite.Cases {
		a := report.Observations[i]
		if a.Name != c.Name || len(c.Answers) != 1 || a.Prompt <= 0 || a.Generated <= 0 || a.Generated > c.MaxTokens ||
			a.Probability != nil || a.Scored != evaluation.NormalizeAnswer(a.Raw, suite.Transforms) || a.Accepted != (a.Scored == evaluation.NormalizeAnswer(c.Answers[0], suite.Transforms)) {
			return nil, 0, 0, errors.New("evaluation: inconsistent memory answer or token counts")
		}
		if a.Accepted {
			correct++
		}
		prompt += a.Prompt
		generated += a.Generated
		answers[c.Name] = a
		families[c.Group] = true
	}
	roles := [...]string{"native", "shuffled", "retrieved", "original", "relevant", "irrelevant"}
	if len(answers) != len(suite.Cases) || len(names) != len(roles)*len(families) || report.Accuracy != float64(correct)/float64(len(suite.Cases)) {
		return nil, 0, 0, errors.New("evaluation: incomplete memory conditions or changed pooled score")
	}
	scores := map[string]int{}
	for _, role := range roles {
		scores[role] = 0
		for family := range families {
			name := names[family+"/"+role]
			a, ok := answers[name]
			if !ok || !strings.HasPrefix(name, family+"/") {
				return nil, 0, 0, errors.New("evaluation: foreign memory answer")
			}
			if a.Accepted {
				scores[role]++
			}
		}
	}
	return scores, prompt, generated, nil
}

// MemoryEvaluations pairs independent records with the predeclared trial.
type MemoryEvaluations struct {
	Profile artifact.ID `json:"profile"`
	Target  artifact.ID `json:"target"`
	Donor   artifact.ID `json:"donor"`
}

type memoryReading struct {
	Recipe    artifact.ID    `json:"recipe"`
	Evidence  artifact.ID    `json:"evidence"`
	Correct   map[string]int `json:"correct"`
	Prompt    int            `json:"prompt_tokens"`
	Generated int            `json:"generated_tokens"`
	Measured  uint64         `json:"measured_ns"`
}

// ScoreMemoryControls compares two verified models on the original
// development gallery. No additional generation or fitting takes place.
func (q QualifiedRelease) ScoreMemoryControls(ctx context.Context, store *overgodb.Store, in MemoryEvaluations, build string) (artifact.Content, error) {
	var zero artifact.Content
	p, err := artifact.RequireJSON[memoryProfile](ctx, store, memoryProfileContract, in.Profile)
	if err != nil {
		return zero, err
	}
	suite, profile, err := q.prepareMemoryControls(ctx, store, p.Build, p.TargetModel, p.TargetRecipe)
	if err != nil || profile.Descriptor.ID != in.Profile || build == "" {
		return zero, errors.Join(err, errors.New("evaluation: memory controls changed or missing scoring build"))
	}
	donor := q.slice.Declaration.Control
	g := q.gallery
	var readings [2]memoryReading
	for i, model := range []SliceModel{{Model: p.TargetModel, Recipe: p.TargetRecipe}, donor} {
		record := [2]artifact.ID{in.Target, in.Donor}[i]
		ev, err := textSuiteProof(ctx, store, suite, model, "memory", record)
		if err != nil || ev.CodeCommit != p.Build || ev.Environment != p.Environment || ev.ModelDefinition != [2]artifact.ID{p.TargetDefinition, p.DonorDefinition}[i] {
			return zero, errors.Join(err, errors.New("evaluation: incompatible memory producer"))
		}
		report, err := evaluation.RequireGeneratedAnswerReport(ctx, store, ev.Report)
		if err != nil || report.Plan != ev.Plan || report.Dataset != ev.Dataset || len(ev.Metrics) != 1 || ev.Metrics[0].Name != "accuracy" || report.Accuracy != ev.Metrics[0].Value {
			return zero, errors.Join(err, errors.New("evaluation: wrong memory report"))
		}
		scores, prompt, generated, err := memoryScores(suite, report, p.Cases)
		if err != nil {
			return zero, err
		}
		// RequireEvaluationEvidence has checked the campaign's model edge
		// and matched the isolated wall measurement to the run duration.
		if ev.Resources == nil || ev.Resources.Scope.Model != model.Model {
			return zero, errors.New("evaluation: missing or foreign memory measurement")
		}
		measured, _ := ev.Resources.Measure(runrecord.ResourceWallNS)
		readings[i] = memoryReading{ev.Recipe, ev.ID, scores, prompt, generated, measured}
	}
	result, err := artifact.JSONContent(artifact.JSONContract(artifact.KindEvidence, "overgo/memory-baseline/v2"), struct {
		Inputs   MemoryEvaluations `json:"inputs"`
		Build    string            `json:"build"`
		Families int               `json:"families"`
		Requests int               `json:"requests_per_model"`
		Gallery  RetrievalCost     `json:"gallery"`
		Target   memoryReading     `json:"target"`
		Donor    memoryReading     `json:"donor"`
	}{in, build, len(g.controls.Cases), len(suite.Cases), g.cost, readings[0], readings[1]})
	if err != nil {
		return zero, err
	}
	id := result.Descriptor.ID
	_, err = artifact.Publish(ctx, store, artifact.Batch{Key: "evaluation/memory-baseline/" + id.String(), Contents: []artifact.Content{result}, Lineage: artifact.DependencyLineage(id, in.Profile, readings[0].Evidence, readings[1].Evidence)})
	return result, err
}

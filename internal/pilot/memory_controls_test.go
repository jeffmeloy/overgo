package pilot

import (
	"context"
	"encoding/json"
	"reflect"
	"slices"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/curation"
	"overgo/internal/evaluation"
	"overgo/internal/overgodbtest"
	"overgo/internal/recipe"
	"overgo/internal/sequencescore"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

func memoryPanel(t *testing.T) curation.ContextPanel {
	t.Helper()
	id := func(kind artifact.Kind, label string) artifact.ID { return testutil.ArtifactID(t, kind, label) }
	panel := curation.ContextPanel{Source: id(artifact.KindDataset, "source"), Split: id(artifact.KindDataset, "split"), Membership: id(artifact.KindDatasetShard, "development"), Protocol: "case-number/v1"}
	for i, family := range []string{"a", "b", "c"} {
		n := []string{"11", "22", "33"}[i]
		panel.Cases = append(panel.Cases, curation.ContextCase{Family: family, Question: "ask " + family,
			Original:   curation.ContextVariant{Context: family, Answer: n},
			Relevant:   curation.ContextVariant{Context: "corrected " + family, Answer: "44"},
			Irrelevant: curation.ContextVariant{Context: "page " + family, Answer: n}})
	}
	panel.ID = testcheck.Must(artifact.JSONID(artifact.KindProfile, panel))(t)
	return panel
}

// TestMemoryControlsFreezeBothModelsBeforeScoring changes one authority at a
// time without changing the prompts, targets or lookup outcomes.
func TestMemoryControlsFreezeBothModelsBeforeScoring(t *testing.T) {
	t.Parallel()
	panel := memoryPanel(t)
	q, target := memoryPairFixture(t)
	freeze := func(q QualifiedRelease, target recipe.Definition) (evaluation.GeneratedAnswerSuite, error) {
		b := memoryBuilderFor(t, q)
		suite, profile, err := b.memoryControls(panel, []int{0, 1, 2}, RetrievalCost{Calls: 6, Elapsed: 123}, planTestCommit, target)
		if err == nil && suite.Source != profile.Descriptor.ID.String() {
			t.Fatal("unbound profile")
		}
		return suite, err
	}
	base := testcheck.Must(freeze(q, target))(t)
	if again := testcheck.Must(freeze(q, target))(t); !reflect.DeepEqual(base, again) {
		t.Fatal("unstable pair")
	}
	for _, edit := range []func(*QualifiedRelease, *recipe.Definition){
		func(_ *QualifiedRelease, r *recipe.Definition) {
			r.Model = testutil.ArtifactID(t, artifact.KindModel, "another model")
		},
		func(_ *QualifiedRelease, r *recipe.Definition) {
			r.Dependencies = slices.Clone(r.Dependencies)
			r.Dependencies[0].Artifact = testutil.ArtifactID(t, artifact.KindModelDefinition, "another definition")
		},
		func(_ *QualifiedRelease, r *recipe.Definition) {
			r.ID = testutil.ArtifactID(t, artifact.KindRecipe, "another target")
		},
		func(q *QualifiedRelease, _ *recipe.Definition) {
			q.slice.Declaration.Control.Recipe = testutil.ArtifactID(t, artifact.KindRecipe, "another donor")
		},
		func(q *QualifiedRelease, _ *recipe.Definition) {
			q.donor = testutil.ArtifactID(t, artifact.KindModelDefinition, "changed donor")
		},
		func(q *QualifiedRelease, _ *recipe.Definition) {
			q.gallery.environment = testutil.ArtifactID(t, artifact.KindEvidence, "another environment")
		},
	} {
		changed, r := q, target
		edit(&changed, &r)
		suite := testcheck.Must(freeze(changed, r))(t)
		if suite.Source == base.Source || !reflect.DeepEqual(suite.Cases, base.Cases) {
			t.Fatal("identity change did not isolate identical controls", suite.Source)
		}
	}
	if _, err := freeze(q, recipe.Definition{}); err == nil {
		t.Fatal("missing target")
	}
	target.Model = q.slice.Declaration.Control.Model
	if _, err := freeze(q, target); err == nil {
		t.Fatal("donor served as its own target")
	}
}

func memoryPairFixture(t *testing.T) (QualifiedRelease, recipe.Definition) {
	t.Helper()
	id := func(kind artifact.Kind, label string) artifact.ID { return testutil.ArtifactID(t, kind, label) }
	var q QualifiedRelease
	q.Handoff.Receipt = id(artifact.KindEvidence, "handoff")
	q.Handoff.Retrieval = id(artifact.KindRun, "retrieval")
	q.slice.Declaration.Control = SliceModel{Model: id(artifact.KindModel, "donor"), Recipe: id(artifact.KindRecipe, "donor")}
	q.donor = id(artifact.KindModelDefinition, "donor")
	q.gallery.environment = id(artifact.KindEvidence, "environment")
	target := recipe.Definition{ID: id(artifact.KindRecipe, "target"), Model: id(artifact.KindModel, "target"), Task: recipe.TaskInference, Dependencies: []recipe.Dependency{{Role: recipe.DependencyDefinition, Artifact: id(artifact.KindModelDefinition, "target")}}}
	return q, target
}

type memoryBuilder interface {
	memoryControls(curation.ContextPanel, []int, RetrievalCost, string, recipe.Definition) (evaluation.GeneratedAnswerSuite, artifact.Content, error)
}

func memoryBuilderFor(t *testing.T, q QualifiedRelease) memoryBuilder {
	t.Helper()
	b, ok := any(q).(memoryBuilder)
	if !ok {
		t.Fatal("the control profile is built before either model is specified")
	}
	return b
}

// TestMemoryControlsReplayRetrievedDocumentsAndSeparateTheOracle exercises
// a unique hit, an incorrect document and a tie on an unmodified gallery.
func TestMemoryControlsReplayRetrievedDocumentsAndSeparateTheOracle(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	store := overgodbtest.Open(t, t.TempDir())
	id := func(kind artifact.Kind, label string) artifact.ID {
		i := testutil.ArtifactID(t, kind, label)
		testutil.PublishArtifact(t, store, i)
		return i
	}
	panel := memoryPanel(t)
	pairs := testcheck.Must(ContextSuite(panel, "retrieval"))(t).([]RetrievalPair)
	vectors := map[string][]float32{"a": {1, 0}, "b": {0, 1}, "c": {0, -1}, "ask a": {1, 0}, "ask b": {1, 0}, "ask c": {-1, 0}}
	reader := &ReleaseRetriever{Store: store, Runtime: RetrievalRuntime{Recipe: id(artifact.KindRecipe, "reader"), Model: id(artifact.KindModel, "embedding"), Projection: id(artifact.KindRecipe, "projector"), Processor: id(artifact.KindProfile, "processor"), Tokenizer: id(artifact.KindFile, "tokenizer"), Files: id(artifact.KindFile, "files"), Policy: id(artifact.KindProfile, "policy"), Kernels: id(artifact.KindFile, "kernels"), Environment: id(artifact.KindEvidence, "env"), CodeCommit: planTestCommit, Width: 2},
		Embed: func(_ context.Context, in RetrievalInput) ([]float32, int, error) { return vectors[in.Text], 1, nil }}
	recorded := testcheck.Must(reader.Rank(ctx, pairs))(t)
	reader.Embed = nil
	type replay interface {
		rank(context.Context, []RetrievalPair) ([]RetrievalResult, []int, error)
	}
	r, ok := any(reader).(replay)
	if !ok {
		t.Fatal("gallery replay loses which document actually won")
	}
	rows, top, err := r.rank(ctx, pairs)
	testcheck.NoError(t, err)
	if !slices.Equal(rows, recorded) || !slices.Equal(top, []int{0, 0, -1}) || reader.Calls != 6 || reader.Reused != 6 {
		t.Fatal("changed ranking, tie or repeated embedding", rows, top, reader)
	}

	q, target := memoryPairFixture(t)
	b := memoryBuilderFor(t, q)
	cost := RetrievalCost{Calls: 6, Elapsed: 123}
	suite, proof, err := b.memoryControls(panel, top, cost, planTestCommit, target)
	testcheck.NoError(t, err)
	var binding struct {
		Handoff, Retrieval, Controls artifact.ID
		Gallery                      RetrievalCost
		Selected                     []int
		Cases                        map[string]string
	}
	testcheck.NoError(t, json.Unmarshal(proof.Data, &binding))
	if binding.Retrieval != q.Handoff.Retrieval || binding.Handoff != q.Handoff.Receipt || binding.Controls != panel.ID ||
		binding.Gallery != cost || !slices.Equal(binding.Selected, top) || suite.Source != proof.Descriptor.ID.String() || len(binding.Cases) != 18 || len(suite.Cases) != 16 {
		t.Fatal("lost retrieval charges, binding or deduplication", binding, len(suite.Cases))
	}
	byName := map[string]evaluation.GeneratedAnswerCase{}
	for _, c := range suite.Cases {
		byName[c.Name] = c
	}
	get := func(name string) evaluation.GeneratedAnswerCase {
		c, found := byName[binding.Cases[name]]
		if !found {
			t.Fatal("missing condition", name)
		}
		return c
	}
	if !reflect.DeepEqual(get("a/retrieved"), get("a/original")) || !reflect.DeepEqual(get("c/retrieved"), get("c/native")) ||
		get("b/retrieved").Prompt != "a\n\nask b" || get("b/retrieved").Answers[0] != "22" || get("b/shuffled").Prompt != "c\n\nask b" ||
		get("b/original").Prompt != "b\n\nask b" || get("c/native").Prompt != "ask c" || get("b/relevant").Answers[0] != "44" || get("b/irrelevant").Answers[0] != "22" {
		t.Fatal("supplied an oracle on a miss, leaked an answer or lost an edit", suite)
	}
	for _, bad := range [][]int{{0, 1}, {0, 1, 3}, {-2, 1, 2}} {
		if _, _, err := b.memoryControls(panel, bad, cost, planTestCommit, target); err == nil {
			t.Fatal("invalid gallery", bad)
		}
	}
	if _, _, err := b.memoryControls(panel, top, RetrievalCost{}, planTestCommit, target); err == nil {
		t.Fatal("free retrieval")
	}
	panel.Cases[0].Question = "changed"
	if _, _, err := b.memoryControls(panel, top, cost, planTestCommit, target); err == nil {
		t.Fatal("stale questions")
	}
}

// TestMemoryControlScoringChecksRawAnswersAndChargesSharedPromptsOnce keeps
// all six comparisons even when only five generations were necessary.
func TestMemoryControlScoringChecksRawAnswersAndChargesSharedPromptsOnce(t *testing.T) {
	t.Parallel()
	suite := evaluation.GeneratedAnswerSuite{Transforms: []string{evaluation.TransformTrimSpace}}
	report := evaluation.GeneratedAnswerReport{Accuracy: 3.0 / 5}
	names := map[string]string{"family/retrieved": "family/original"}
	for _, role := range []string{"original", "relevant", "irrelevant", "native", "shuffled"} {
		name := "family/" + role
		names[name] = name
		correct := role != "native" && role != "shuffled"
		answer, got := "12", "12"
		if role == "relevant" {
			answer, got = "13", "13"
		}
		if !correct {
			got = "99"
		}
		suite.Cases = append(suite.Cases, evaluation.GeneratedAnswerCase{Name: name, Group: "family", Prompt: role, Answers: []string{answer}, MaxTokens: 3})
		report.Observations = append(report.Observations, evaluation.GeneratedAnswerObservation{Name: name, Raw: " " + got + " ", Scored: got, Accepted: correct, Prompt: 10, Generated: 3})
	}
	scores, prompt, generated, err := memoryScores(suite, report, names)
	testcheck.NoError(t, err)
	if !reflect.DeepEqual(scores, map[string]int{"native": 0, "shuffled": 0, "retrieved": 1, "original": 1, "relevant": 1, "irrelevant": 1}) || prompt != 50 || generated != 15 {
		t.Fatal("wrong condition totals or double charged the retrieval hit", scores, prompt, generated)
	}
	for _, change := range []func(*evaluation.GeneratedAnswerReport){
		func(r *evaluation.GeneratedAnswerReport) { r.Observations = r.Observations[1:] },
		func(r *evaluation.GeneratedAnswerReport) { r.Observations[0].Name = r.Observations[1].Name },
		func(r *evaluation.GeneratedAnswerReport) { r.Observations[0].Raw = "99" },
		func(r *evaluation.GeneratedAnswerReport) { r.Observations[0].Scored = "99" },
		func(r *evaluation.GeneratedAnswerReport) { r.Observations[0].Accepted = false },
		func(r *evaluation.GeneratedAnswerReport) { r.Observations[0].Generated++ },
		func(r *evaluation.GeneratedAnswerReport) { r.Observations[0].Prompt = 0 },
		func(r *evaluation.GeneratedAnswerReport) { r.Accuracy = 1 },
	} {
		bad := report
		bad.Observations = slices.Clone(report.Observations)
		change(&bad)
		if _, _, _, err := memoryScores(suite, bad, names); err == nil {
			t.Fatal("changed answer or charge accepted", bad)
		}
	}
	names["family/retrieved"] = "another/original"
	if _, _, _, err := memoryScores(suite, report, names); err == nil {
		t.Fatal("borrowed another family's answer")
	}
	delete(names, "family/retrieved")
	if _, _, _, err := memoryScores(suite, report, names); err == nil {
		t.Fatal("missing retrieval condition")
	}
}

// TestMemoryRecallUsesWholeAnswersAndUnrelatedNumbers checks equal-length
// alternatives and the exact released prompts including wrong documents.
func TestMemoryRecallUsesWholeAnswersAndUnrelatedNumbers(t *testing.T) {
	t.Parallel()
	panel := memoryPanel(t)
	for i, edit := range []string{"12", "23", "34"} {
		panel.Cases[i].Relevant.Answer = edit
	}
	bind := func() {
		panel.ID = artifact.ID{}
		panel.ID = testcheck.Must(artifact.JSONID(artifact.KindProfile, panel))(t)
	}
	bind()
	q, target := memoryPairFixture(t)
	greedy, _, err := q.memoryControls(panel, []int{0, 1, 2}, RetrievalCost{Calls: 6, Elapsed: 123}, planTestCommit, target)
	testcheck.NoError(t, err)
	raw := testcheck.Must(ContextSuite(panel, "recall"))(t)
	suite := raw.(evaluation.ProbabilityMassSuite)
	if len(suite.Cases) != 15 || suite.Source != panel.ID.String() || suite.Normalization != sequencescore.NormalizationSum || len(greedy.Cases) != len(suite.Cases) {
		t.Fatal("missing family or full answer", suite)
	}
	for i, c := range suite.Cases {
		g := greedy.Cases[i]
		if c.Name != g.Name || c.Prompt != g.Prompt || !slices.Equal(c.Candidates, []string{"11", "12", "22", "23", "33", "34"}) || len(c.Positive) != len(c.Candidates) {
			t.Fatal("changed prompt or choice population", c)
		}
		for j, v := range c.Candidates {
			if c.Positive[j] != (v == g.Answers[0]) {
				t.Fatal("mislabelled answer", c)
			}
		}
	}
	if suite.Cases[9].Prompt != "ask a" || suite.Cases[10].Prompt != "b\n\nask a" || suite.Cases[14].Prompt != "a\n\nask c" {
		t.Fatal("leaked the right answer or broke document rotation")
	}
	panel.Cases[1].Question = "different"
	if _, err := ContextSuite(panel, "recall"); err == nil {
		t.Fatal("accepted changed input")
	}
	panel.Cases[1].Question = "ask b"
	panel.Cases[2].Original.Answer = "333"
	panel.Cases[2].Irrelevant.Answer = "333"
	panel.Cases[2].Relevant.Answer = "334"
	bind()
	if _, err := ContextSuite(panel, "recall"); err == nil {
		t.Fatal("only a last-digit control for one family")
	}
	another := panel.Cases[2]
	another.Family, another.Question = "d", "ask d"
	another.Original.Answer, another.Irrelevant.Answer, another.Relevant.Answer = "444", "444", "445"
	another.Original.Context = "d"
	panel.Cases = append(panel.Cases, another)
	bind()
	mixed := testcheck.Must(ContextSuite(panel, "recall"))(t).(evaluation.ProbabilityMassSuite)
	for _, c := range mixed.Cases {
		if len(c.Candidates) != 4 || len(c.Candidates[0]) != len(c.Candidates[3]) {
			t.Fatal("different digit counts competed", c)
		}
	}
	panel.Cases[1].Relevant.Answer = "22"
	bind()
	if _, err := ContextSuite(panel, "recall"); err == nil {
		t.Fatal("indistinguishable correction")
	}
}

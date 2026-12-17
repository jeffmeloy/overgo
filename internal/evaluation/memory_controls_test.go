package evaluation

import (
	"context"
	"encoding/json"
	"reflect"
	"slices"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/curation"
	"overgo/internal/overgodbtest"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// TestMemoryControlsReplayRetrievedDocumentsAndSeparateTheOracle exercises
// a unique hit, an incorrect document and a tie on an unmodified gallery.
func TestMemoryControlsReplayRetrievedDocumentsAndSeparateTheOracle(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	store := overgodbtest.Open(t, t.TempDir())
	id := func(kind artifact.Kind, label string) artifact.ID {
		i := planID(t, kind, label)
		testutil.PublishArtifact(t, store, i)
		return i
	}
	panel := curation.ContextPanel{Source: id(artifact.KindDataset, "source"), Split: id(artifact.KindDataset, "split"), Membership: id(artifact.KindDatasetShard, "development"), Protocol: "case-number/v1"}
	for i, family := range []string{"a", "b", "c"} {
		n := []string{"11", "22", "33"}[i]
		panel.Cases = append(panel.Cases, curation.ContextCase{Family: family, Question: "ask " + family,
			Original:   curation.ContextVariant{Context: family, Answer: n},
			Relevant:   curation.ContextVariant{Context: "corrected " + family, Answer: "44"},
			Irrelevant: curation.ContextVariant{Context: "page " + family, Answer: n}})
	}
	panel.ID = testcheck.Must(artifact.JSONID(artifact.KindProfile, panel))(t)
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

	q := QualifiedRelease{}
	q.Handoff.Receipt = id(artifact.KindEvidence, "handoff")
	q.Handoff.Retrieval = id(artifact.KindRun, "retrieval")
	type builder interface {
		memoryControls(curation.ContextPanel, []int, RetrievalCost, string) (GeneratedAnswerSuite, artifact.Content, error)
	}
	b, ok := any(q).(builder)
	if !ok {
		t.Fatal("missing memory comparison")
	}
	cost := RetrievalCost{Calls: 6, Elapsed: 123}
	suite, proof, err := b.memoryControls(panel, top, cost, planTestCommit)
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
	byName := map[string]GeneratedAnswerCase{}
	for _, c := range suite.Cases {
		byName[c.Name] = c
	}
	get := func(name string) GeneratedAnswerCase {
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
		if _, _, err := b.memoryControls(panel, bad, cost, planTestCommit); err == nil {
			t.Fatal("invalid gallery", bad)
		}
	}
	if _, _, err := b.memoryControls(panel, top, RetrievalCost{}, planTestCommit); err == nil {
		t.Fatal("free retrieval")
	}
	panel.Cases[0].Question = "changed"
	if _, _, err := b.memoryControls(panel, top, cost, planTestCommit); err == nil {
		t.Fatal("stale questions")
	}
}

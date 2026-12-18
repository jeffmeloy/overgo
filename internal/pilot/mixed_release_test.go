package pilot

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/curation"
	"overgo/internal/dataset"
	"overgo/internal/overgodbtest"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// TestQualifiedMixedSliceBindsNativeRecipesAndProtectedViews rejects rankings backed by unrelated or missing vectors.
func TestQualifiedMixedSliceBindsNativeRecipesAndProtectedViews(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	store := overgodbtest.Open(t, t.TempDir())
	id := func(kind artifact.Kind, label string) artifact.ID { return testutil.ArtifactID(t, kind, label) }
	files := testcheck.Must(artifact.JSONContent(artifact.JSONContract(artifact.KindFile, "overgo/retrieval-files/v1"), map[string]string{"tokenizer.json": "changed"}))(t)
	runtime := RetrievalRuntime{Model: id(artifact.KindModel, "model"), Recipe: id(artifact.KindRecipe, "text"), Projection: id(artifact.KindRecipe, "image"), Processor: id(artifact.KindProfile, "processor"), Tokenizer: id(artifact.KindFile, "tokenizer"), Files: files.Descriptor.ID, Policy: id(artifact.KindProfile, "policy"), Kernels: id(artifact.KindFile, "kernels"), Environment: planEnvironment(t, "cpu").ID, CodeCommit: planTestCommit, Width: 2}
	reading := RetrievalReading{Runtime: runtime, Controls: id(artifact.KindProfile, "controls"), Slice: id(artifact.KindProfile, "slice"), Native: id(artifact.KindEvidence, "native")}
	stage := id(artifact.KindEvidence, "foreign stage")
	_, err := store.Commit(ctx, artifact.Batch{Key: "test/foreign", Artifacts: []artifact.Descriptor{{ID: stage}, {ID: runtime.Recipe}, {ID: runtime.Projection}, {ID: runtime.Environment}, {ID: reading.Native}}})
	testcheck.NoError(t, err)
	for _, name := range []string{"a", "b"} {
		reading.Text = append(reading.Text, RetrievalResult{Pair: RetrievalPair{Family: name, Query: name, Text: name + " document"}, Rank: 1, Query: stage, Document: stage})
		reading.Images = append(reading.Images, RetrievalResult{Pair: RetrievalPair{Family: "pair", Query: name, Image: id(artifact.KindOutput, name)}, Rank: 1, Query: stage, Document: stage})
	}
	before, _ := store.Head()
	if _, err := reading.Record(ctx, store, files, RetrievalCost{Reused: 8, Elapsed: 1}); err == nil {
		t.Fatal("a foreign stage was sufficient to register text and image results")
	}
	if after, _ := store.Head(); after != before {
		t.Fatal("invalid reading changed the store")
	}
}

type failedHandoff struct{ artifact.Repository }

// Commit refuses the terminal batch without touching its repository.
func (f failedHandoff) Commit(context.Context, artifact.Batch) (artifact.CommitID, error) {
	return artifact.CommitID{}, errors.New("failed write")
}

func mixedFixture(t *testing.T) (artifact.Repository, mixedShard, dataset.Handoff) {
	t.Helper()
	store := overgodbtest.Open(t, t.TempDir())
	id := func(kind artifact.Kind, label string) artifact.ID {
		v := testutil.ArtifactID(t, kind, label)
		testutil.PublishArtifact(t, store, v)
		return v
	}
	var rows []dataset.RelatedRecord
	for i := range 64 {
		rows = append(rows, dataset.RelatedRecord{ID: fmt.Sprint(i)})
	}
	source := id(artifact.KindDataset, "source")
	panel := testcheck.Must(dataset.SealCandidate(source, rows, []string{"0"}, nil))(t)
	proof := dataset.Handoff{Retrieval: id(artifact.KindRun, "retrieval"), Continuation: id(artifact.KindRun, "continuation"), Greedy: id(artifact.KindRun, "greedy"), MOSS: id(artifact.KindRun, "moss")}
	s := mixedShard{
		Text: panel, Records: map[string][]dataset.Record{}, Conversations: map[string]dataset.Conversation{},
		Native: id(artifact.KindEvidence, "native"), Continuation: id(artifact.KindEvidence, "scored"), Greedy: id(artifact.KindEvidence, "generated"), Rewriter: id(artifact.KindRecipe, "rewriter"),
		Slice: id(artifact.KindProfile, "slice"), Retrieval: proof.Retrieval,
		Controls: curation.ContextPanel{Source: source, Split: panel.Split, Membership: panel.Views["development"].Membership, Protocol: "case-number/v1", TrainingExposure: "unknown"},
	}
	for _, role := range []string{"fit", "development"} {
		m := testcheck.Must(panel.View(role, panel.Views[role].Membership))(t)
		s.Records[role] = m.Records
		for _, row := range m.Records {
			s.Conversations[row.ID] = dataset.Conversation{Messages: []dataset.ChatMessage{{Role: "user", Content: "source-" + row.ID}}}
			if role == "development" {
				s.Controls.Cases = append(s.Controls.Cases, curation.ContextCase{Family: row.Group, Conversation: row.ID, Question: "q" + row.ID, Original: curation.ContextVariant{Context: "d" + row.ID}})
			}
		}
	}
	s.Controls.ID = testcheck.Must(artifact.JSONID(artifact.KindProfile, s.Controls))(t)
	return store, s, proof
}

// TestHandoffRequiresTextAndMOSSReceiptsAndDeniesAuditReads checks both aliases across refusal, retry and role reads.
func TestHandoffRequiresTextAndMOSSReceiptsAndDeniesAuditReads(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	store, s, proof := mixedFixture(t)
	panel := s.Text
	before, _ := store.Head()
	for _, missing := range []*artifact.ID{&s.Native, &s.Greedy, &s.Continuation, &proof.MOSS, &proof.Continuation, &proof.Greedy, &proof.Retrieval} {
		original := *missing
		*missing = artifact.ID{}
		if _, err := s.publish(ctx, store, proof, artifact.ID{}, true); err == nil {
			t.Fatal("accepted incomplete consumers")
		}
		*missing = original
	}
	if _, err := s.publish(ctx, failedHandoff{store}, proof, artifact.ID{}, true); err == nil {
		t.Fatal("lost write failure")
	}
	dry := testcheck.Must(s.publish(ctx, store, proof, artifact.ID{}, false))(t)
	if head, _ := store.Head(); head != before || testcheck.Must(dataset.CurrentHandoff(ctx, store))(t) != nil {
		t.Fatal("a refused attempt or dry run moved an alias")
	}
	first := testcheck.Must(s.publish(ctx, store, proof, artifact.ID{}, true))(t)
	committed, _ := store.Head()
	if dry != first || *testcheck.Must(dataset.CurrentHandoff(ctx, store))(t) != first || testcheck.Must(s.publish(ctx, store, proof, artifact.ID{}, true))(t) != first {
		t.Fatal("receipt differs on replay")
	}
	for _, role := range []string{"fit", "development"} {
		view := testcheck.Must(ReleasedText(ctx, store, first.Release, role, panel.Views[role].Membership))(t)
		if len(view) != len(s.Records[role]) {
			t.Fatal("wrong role size")
		}
		for _, row := range s.Records[role] {
			if view[row.ID].Messages[0].Content != "source-"+row.ID {
				t.Fatal("lost source text")
			}
		}
		for _, sealed := range []string{"audit", "comparison", "eval"} {
			if _, err := ReleasedText(ctx, store, first.Release, role, panel.Views[sealed].Membership); err == nil {
				t.Fatal("opened sealed membership")
			}
			if _, err := ReleasedText(ctx, store, first.Release, sealed, panel.Views[sealed].Membership); err == nil {
				t.Fatal("opened sealed role")
			}
		}
	}
	s.Exclusions = append(s.Exclusions, "different scope")
	if _, err := s.publish(ctx, store, proof, artifact.ID{}, true); err == nil {
		t.Fatal("accepted stale predecessor")
	}
	if head, _ := store.Head(); head != committed {
		t.Fatal("replay or stale edit changed storage")
	}
	next := testcheck.Must(s.publish(ctx, store, proof, first.Receipt, true))(t)
	if first.Release == next.Release || *testcheck.Must(dataset.CurrentHandoff(ctx, store))(t) != next {
		t.Fatal("authorized release did not change both bindings")
	}
}

// TestReleasedMemoryBindsOnlyTheCurrentOpenViews checks the measured address
// population, sealed memberships, project isolation and repeat publication.
func TestReleasedMemoryBindsOnlyTheCurrentOpenViews(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	store, s, proof := mixedFixture(t)
	for key, conv := range s.Conversations {
		conv.Messages = append(conv.Messages, dataset.ChatMessage{Role: dataset.RoleSystem, Content: "private system instructions"})
		s.Conversations[key] = conv
	}
	first := testcheck.Must(s.publish(ctx, store, proof, artifact.ID{}, true))(t)
	type measurer interface {
		MeasureReleasedMemory(context.Context, artifact.Repository, string, dataset.MemoryLayout) (artifact.Content, error)
	}
	q, ok := any(QualifiedRelease{Handoff: first}).(measurer)
	if !ok {
		t.Fatal("missing shared address measurement on the qualified handoff")
	}
	layout := dataset.MemoryLayout{Project: "composition", Revision: "first", Rows: 65536}
	measure := func() (artifact.Content, error) { return q.MeasureReleasedMemory(ctx, store, planTestCommit, layout) }
	report := testcheck.Must(measure())(t)
	held := testcheck.Must(artifact.RequireTypedContent(ctx, store, report.Descriptor.ID))(t)
	var result struct {
		Handoff, Release, Fit, Development artifact.ID
		Report                             dataset.MemoryReport
	}
	testcheck.NoError(t, json.Unmarshal(held.Data, &result))
	fit, dev := s.Text.Views["fit"], s.Text.Views["development"]
	if result.Handoff != first.Receipt || result.Release != first.Release || result.Fit != fit.Membership || result.Development != dev.Membership || result.Report.Layout != layout ||
		result.Report.Fit.Keys != 3*fit.Records || result.Report.Development.Keys != 3*dev.Records || result.Report.Development.InFit != 1 ||
		bytes.Contains(held.Data, []byte("source-")) || bytes.Contains(held.Data, []byte("private system")) {
		t.Fatal("wrong or disclosed population", result)
	}
	before, _ := store.Head()
	if testcheck.Must(measure())(t).Descriptor.ID != report.Descriptor.ID {
		t.Fatal("address replay changed")
	}
	if after, _ := store.Head(); before != after {
		t.Fatal("replay wrote again")
	}
	layout.Project = "another"
	if testcheck.Must(measure())(t).Descriptor.ID == report.Descriptor.ID {
		t.Fatal("project reused an earlier study")
	}
	s.Exclusions = append(s.Exclusions, "scope changed")
	testcheck.Must(s.publish(ctx, store, proof, first.Receipt, true))(t)
	if _, err := measure(); err == nil {
		t.Fatal("accepted stale memory handoff")
	}
}

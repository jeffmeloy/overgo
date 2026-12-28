package trainingworkflow

import (
	"encoding/json"
	"fmt"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataset"
	"overgo/internal/evaluation"
	"overgo/internal/modelrecipe"
	"overgo/internal/overgodb"
	"overgo/internal/overgodbtest"
	"overgo/internal/runrecord"
	"overgo/internal/testcheck"
)

func TestRetentionPairsCheckpointWithBase(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	roots, store := overgodbtest.DataRoot(t)
	id := derivedIdentity(t, "retention/")
	base, trained := id(artifact.KindModel, "base"), id(artifact.KindModel, "trained")
	source := id(artifact.KindDataset, "source")
	checkpoint := recordedCheckpoint(t, store, base, source, id(artifact.KindDatasetShard, "split"))
	commit := func(batch artifact.Batch) {
		t.Helper()
		testcheck.Must(store.Commit(ctx, batch))(t)
	}
	commit(artifact.Batch{Key: "model", Artifacts: []artifact.Descriptor{{ID: trained}}, Lineage: []artifact.Lineage{
		{Child: trained, Parent: checkpoint.ID(), Relation: artifact.RelationProducedBy},
		{Child: trained, Parent: base, Relation: artifact.RelationTrainedFrom},
	}})
	read := func() CheckpointReading {
		t.Helper()
		replay := testcheck.Must(overgodb.OpenReadOnly(roots.Store))(t)
		defer replay.Close()
		head, _ := replay.Head()
		got := testcheck.Must(ReadRetention(ctx, replay, checkpoint.ID()))(t)
		if after, _ := replay.Head(); head != after || got.Base != base {
			t.Fatal("reading changed the journal or used another base")
		}
		return got
	}
	if got := read(); got.Shared != nil || len(got.Suites) != 0 {
		t.Fatalf("legacy checkpoint inferred evidence: %+v", got)
	}
	session := SessionAuthority{use: &inputUse{dataset: source, policy: id(artifact.KindEvidence, "policy")}}
	testcheck.Must(session.CheckInputs([]TrainingItem{BytesItem("example", []byte("retention/source"))}, nil))(t)
	testcheck.NoError(t, session.RecordInputs(ctx, store, checkpoint, nil))

	// One report group, six independent problems. The two variants of a
	// problem can move together, and some declared cases lack an answer.
	publish := func(model artifact.ID, driver, results string, legacy bool) artifact.ID {
		t.Helper()
		name := model.DigestHex()
		who := modelrecipe.ProgramIdentity{Model: model, Recipe: id(artifact.KindRecipe, name), Definition: id(artifact.KindModelDefinition, name)}
		commit(artifact.Batch{Key: "identity/" + name, Artifacts: []artifact.Descriptor{{ID: who.Recipe}, {ID: who.Definition}}})
		env := testcheck.Must(runrecord.NewEnvironment(runrecord.Environment{Host: "fixture", OS: "fixture", Arch: "fixture", Device: "host", Backend: "host", Driver: driver}))(t)
		revision := strings.Repeat("a", 40)
		campaign := testcheck.Must(evaluation.NewCampaign(store, nil, who, env, revision))(t)
		suite := evaluation.GeneratedAnswerSuite{Kind: evaluation.GeneratedAnswerKind, Schema: "fixture", Source: "retention"}
		var records []dataset.Record
		var answers []evaluation.GeneratedAnswerObservation
		for i, result := range results {
			key := fmt.Sprintf("case-%d", i)
			suite.Cases = append(suite.Cases, evaluation.GeneratedAnswerCase{Name: key, Prompt: key, Group: "category", Answers: []string{"yes"}, MaxTokens: 1})
			records = append(records, dataset.Record{ID: key, Group: fmt.Sprintf("problem-%d", max(0, i-1))})
			if result != '-' {
				answers = append(answers, evaluation.GeneratedAnswerObservation{Name: key, Accepted: result == '1'})
			}
		}
		compiled := testcheck.Must(evaluation.CompileSuite(testcheck.Must(json.Marshal(suite))(t), campaign.Authorities()))(t)
		testcheck.NoError(t, campaign.PublishPlan(ctx, compiled))
		d := compiled.Descriptor()
		report := testcheck.Must(artifact.JSONContent(artifact.DocumentContract{
			Kind: artifact.KindEvaluation, MediaType: "application/vnd.overgo.generated-answer-report+json", Schema: "overgo/generated-answer-report/v1",
		}, evaluation.GeneratedAnswerReport{Version: 1, Plan: d.Plan, Dataset: d.Dataset, Observations: answers}))(t)
		run := testcheck.Must(runrecord.NewBoundRun(who.Recipe, runrecord.OutcomeSucceeded, []artifact.ID{d.Plan}, []artifact.ID{report.Descriptor.ID}, "", revision, env.ID, 1, nil))(t)
		record := testcheck.Must(runrecord.NewEvaluation(who.Recipe, run.ID, d.Dataset, []runrecord.Metric{{Name: "accuracy", Direction: runrecord.DirectionMaximize}}))(t)
		contents := []artifact.Content{report, testcheck.Must(run.Content())(t)}
		if !legacy {
			units := testcheck.Must(dataset.NewMembership(d.Dataset, 0, dataset.SliceViewComparison, records))(t)
			contents = append(contents, testcheck.Must(units.Content())(t))
			record.Units = units.ID
			record = testcheck.Must(record.UnderState(""))(t)
		}
		lineage := append(run.ModelLineage(model), record.Lineage()...)
		lineage = append(lineage, artifact.Lineage{Child: record.ID, Parent: model, Relation: artifact.RelationDependsOn})
		commit(testcheck.Must(artifact.NewDocumentBatch("result/"+record.ID.String(), append(contents, testcheck.Must(record.Content())(t)), lineage, nil))(t))
		return record.ID
	}
	// No shared answers, an empty report and a second suite must
	// each remain visible without supplying a sign or a fabricated tie.
	publish(base, "other", "1-", false)
	publish(trained, "other", "-0", false)
	if r := read().Suites[0]; r.BaseOnly != 1 || r.CandidateOnly != 1 || r.Tied != 0 || r.UnitLosses.Pairs != 0 || r.Unknown == "" {
		t.Fatalf("no overlap: %+v", r)
	}
	publish(trained, "other", "--", false)
	if r := read().Suites[0]; r.Unknown == "" || r.UnitLosses.Pairs != 0 || r.Tied != 0 {
		t.Fatalf("missing outcomes: %+v", r)
	}
	left := publish(base, "one", "11100101--", false)
	right := publish(trained, "one", "0001010-1-", false)
	publish(trained, "changed", "1111111111", false)
	got := read()
	if got.Shared == nil || *got.Shared != 0 || len(got.Suites) != 3 {
		t.Fatalf("expected input evidence and both suites under their protocols: %+v", got)
	}
	unpaired, paired := got.Suites[0], got.Suites[1]
	if unpaired.Baseline.Valid() || unpaired.Unknown == "" || unpaired.UnitLosses.Pairs != 0 {
		t.Fatalf("crossed environments: %+v", unpaired)
	}
	if paired.Name != "retention" || paired.Baseline != left || paired.Candidate != right || paired.Lost != 3 || paired.Gained != 1 || paired.Tied != 3 || paired.BaseOnly != 1 || paired.CandidateOnly != 1 || paired.Neither != 1 ||
		paired.UnitLosses.Wins != 2 || paired.UnitLosses.Losses != 1 || paired.UnitLosses.Tail != 0.5 || paired.Power != evaluation.SignPower(6) || paired.Power.Wins == 0 {
		t.Fatalf("partial overlap, two losing units and one gaining: %+v", paired)
	}
	publish(trained, "one", "11100101--", false)
	if r := read().Suites[0]; r.UnitLosses.Pairs != 7 || r.UnitLosses.Tail != 1 || r.Tied != 8 || r.Neither != 2 {
		t.Fatalf("zero discordances: %+v", r)
	}
	publish(trained, "one", "01100101--", true)
	if r := read().Suites[0]; r.Lost != 1 || r.UnitLosses.Pairs != 0 || r.Power.Pairs != 0 || r.Unknown == "" {
		t.Fatalf("legacy report group credited as independent: %+v", r)
	}
}

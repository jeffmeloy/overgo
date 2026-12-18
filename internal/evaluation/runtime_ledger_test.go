package evaluation

import (
	"context"
	"encoding/json"
	"errors"
	"slices"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/modelapi"
	"overgo/internal/modelrecipe"
	"overgo/internal/overgodb"
	"overgo/internal/overgodbtest"
	"overgo/internal/runrecord"
	"overgo/internal/sequencescore"
	"overgo/internal/testcheck"
	"overgo/internal/tokenizer"
)

const runtimeLedgerCommit = "0123456789abcdef0123456789abcdef01234567"

type observedRuntime struct {
	generateCalls int
}

func (runtime *observedRuntime) Generate(
	ctx context.Context,
	prompt string,
	options modelapi.GenerateOptions,
) ([]tokenizer.TokenID, string, error) {
	runtime.generateCalls++
	return (exactGenerator{pieces: []string{"o", "k"}}).Generate(ctx, prompt, options)
}

func (*observedRuntime) ScoreContinuations(
	context.Context,
	string,
	[]string,
) ([]sequencescore.Score, error) {
	return nil, nil
}

func TestIsolatedModelPerformanceEvidence(t *testing.T) {
	t.Parallel()
	testCampaignPublication(t, LifecycleIsolated, false)
}

// changedRunEdges substitutes only the edges of the measured attempt.
type changedRunEdges struct {
	artifact.Reader
	run               artifact.ID
	parents, children []artifact.Lineage
}

func (r changedRunEdges) Parents(ctx context.Context, id artifact.ID) ([]artifact.Lineage, error) {
	if id == r.run {
		return slices.Clone(r.parents), nil
	}
	return r.Reader.Parents(ctx, id)
}

func (r changedRunEdges) Children(ctx context.Context, id artifact.ID) ([]artifact.Lineage, error) {
	if id == r.run {
		return slices.Clone(r.children), nil
	}
	return r.Reader.Children(ctx, id)
}

func checkCampaignEdges(t *testing.T, store artifact.Reader, evidence EvaluationEvidence, model artifact.ID) {
	t.Helper()
	ctx, id := t.Context(), evidence.Run
	if _, err := runrecord.RequireExactRun(ctx, store, id); err == nil {
		t.Fatal("a plain run admitted the campaign's extra model dependency")
	}
	parents := testcheck.Must(store.Parents(ctx, id))(t)
	children := testcheck.Must(store.Children(ctx, id))(t)
	other := artifact.Lineage{Child: id, Parent: planID(t, artifact.KindModel, "unrelated"), Relation: artifact.RelationDependsOn}
	missing := slices.DeleteFunc(slices.Clone(parents), func(e artifact.Lineage) bool { return e.Parent == model })
	if len(missing)+1 != len(parents) {
		t.Fatal("expected a single model dependency", parents)
	}
	noReport := slices.DeleteFunc(slices.Clone(children), func(e artifact.Lineage) bool { return e.Child == evidence.Report })
	extra := artifact.Lineage{Parent: id, Child: planID(t, artifact.KindEvaluation, "another report"), Relation: artifact.RelationProducedBy}
	for name, r := range map[string]changedRunEdges{
		"missing model":  {store, id, missing, children},
		"another model":  {store, id, append(slices.Clip(missing), other), children},
		"extra model":    {store, id, append(slices.Clip(parents), other), children},
		"missing report": {store, id, parents, noReport},
		"extra report":   {store, id, parents, append(slices.Clip(children), extra)},
	} {
		if _, err := RequireEvaluationEvidence(ctx, r, evidence.ID); err == nil {
			t.Error("accepted changed campaign lineage", name)
		}
	}
}

func TestResidentCampaignPublication(t *testing.T) {
	t.Parallel()
	t.Run("success", func(t *testing.T) { testCampaignPublication(t, LifecycleResident, false) })
	t.Run("publication recovery", func(t *testing.T) { testCampaignPublication(t, LifecycleResident, true) })
}

type publicationFaultStore struct {
	*overgodb.Store
	fail bool
}

var errPublicationFixture = errors.New("fixture publication failure")

func (store *publicationFaultStore) Commit(ctx context.Context, batch artifact.Batch) (artifact.CommitID, error) {
	if store.fail && strings.HasPrefix(batch.Key, "evaluation/run/") {
		return artifact.CommitID{}, errPublicationFixture
	}
	return store.Store.Commit(ctx, batch)
}

func testCampaignPublication(t *testing.T, lifecycle lifecycle, failPublication bool) {
	t.Helper()
	ctx := t.Context()
	root := t.TempDir()
	database := testcheck.Must(overgodb.Create(root))(t)
	store := &publicationFaultStore{Store: database, fail: failPublication}
	t.Cleanup(func() { _ = store.Close() })
	identity := modelrecipe.ProgramIdentity{
		Model:      planID(t, artifact.KindModel, "model"),
		Definition: planID(t, artifact.KindModelDefinition, "definition"),
		Recipe:     planID(t, artifact.KindRecipe, "active recipe"),
	}
	if _, err := store.Commit(ctx, artifact.Batch{
		Key: "fixture/active-recipe",
		Artifacts: []artifact.Descriptor{
			{ID: identity.Model}, {ID: identity.Definition}, {ID: identity.Recipe},
		},
	}); err != nil {
		t.Fatal(err)
	}
	environment := testcheck.Must(runrecord.NewEnvironment(runrecord.Environment{
		Host: "fixture", OS: "fixture", Arch: "fixture", Device: "fixture",
		Backend: "fixture", Driver: "fixture",
	}))(t)
	runtime := &observedRuntime{}
	campaign := testcheck.Must(newCampaign(store, runtime, identity, environment, runtimeLedgerCommit, lifecycle))(t)
	source := testcheck.Must(json.Marshal(exactFixture()))(t)
	suite := testcheck.Must(CompileSuite(source, campaign.Authorities()))(t)
	result, err := campaign.Evaluate(ctx, suite)
	if failPublication {
		if !errors.Is(err, errPublicationFixture) || result.Report.Kind() != artifact.KindEvaluation ||
			len(result.Metrics) == 0 || result.Run.Valid() || result.Evidence.Valid() || result.Evaluation.Valid() {
			t.Fatalf("publication failure lost report or claimed completion: %+v, %v", result, err)
		}
		retained := result.Report
		testcheck.NoError(t, store.Close())
		database = testcheck.Must(overgodb.Create(root))(t)
		store = &publicationFaultStore{Store: database}
		campaign = testcheck.Must(newCampaign(store, runtime, identity, environment, runtimeLedgerCommit, lifecycle))(t)
		result, err = campaign.Evaluate(ctx, suite)
		if result.Report != retained || runtime.generateCalls != len(exactFixture().Cases) {
			t.Fatalf("restart reacquired completed generation: report=%s, calls=%d", result.Report, runtime.generateCalls)
		}
	}
	testcheck.NoError(t, err)
	evidence := testcheck.Must(RequireEvaluationEvidence(ctx, store, result.Evidence))(t)
	wall, wallObserved := result.Resources.Measure(runrecord.ResourceWallNS)
	_, gpuObserved := result.Resources.Measure(runrecord.ResourceGPUNS)
	if !wallObserved || wall == 0 || gpuObserved ||
		result.Resources.Scope.Model != identity.Model || result.Resources.Scope.Hardware != environment.ID ||
		result.Resources.Scope.Workload != suite.Plan().Identity() || result.Resources.Scope.Attempt != result.Run {
		t.Fatalf("isolated resource evidence = %+v; bundle = %+v", result.Resources, evidence)
	}
	if lifecycle == LifecycleIsolated {
		if evidence.Resources == nil || evidence.ResourceObservation.Kind() != artifact.KindEvidence {
			t.Fatal("isolated resource proof absent")
		}
		checkCampaignEdges(t, store, evidence, identity.Model)
	} else {
		if evidence.Resources != nil || evidence.ResourceObservation.Valid() {
			t.Fatal("resident evaluation claimed isolated resources")
		}
		run := testcheck.Must(runrecord.RequireRun(ctx, store, result.Run))(t)
		observationID, found, err := artifact.ResolveAlias(ctx, store, runrecord.ObservationChunkAlias(run.ID))
		if err != nil || !found {
			t.Fatalf("resident observation absent: %v", err)
		}
		observation, err := runrecord.RequireObservationChunkSummary(ctx, store, observationID)
		if err != nil || observation.Aggregate.Scope.Attempt != run.ID {
			t.Fatalf("resident observation differs: %+v, %v", observation, err)
		}
		record := testcheck.Must(runrecord.NewEvaluation(identity.Recipe, run.ID, suite.plan.Dataset(), result.Metrics))(t)
		if _, err := newEvaluationEvidence(ctx, store, suite.plan, suite.acceptance, suite.evaluator,
			result.Report, run, record, &observation); err == nil {
			t.Fatal("resident observation accepted as isolated proof")
		}
	}
	history := testcheck.Must(campaign.History(ctx, []CompiledSuite{suite}, 1))(t)
	if runtime.generateCalls != len(exactFixture().Cases) || len(history) != 1 {
		t.Fatalf("runtime calls/history = %d/%d", runtime.generateCalls, len(history))
	}
	entry := history[0]
	if entry.Run != result.Run || entry.Evaluation != result.Evaluation || entry.Report != result.Report ||
		entry.Recipe != identity.Recipe || entry.Dataset != suite.Descriptor().Dataset ||
		entry.Outcome != runrecord.OutcomeSucceeded || len(entry.Metrics) != len(result.Metrics) {
		t.Fatalf("indexed history = %+v; result = %+v", entry, result)
	}
}

// TestEvaluationHistoryAcrossCommit walks a campaign's history over two
// pages, the newest run being another recipe's, while a write commits
// between the walk's reads: an unrelated artifact, or a newer run of the
// campaign's own. The walk answers the history at the head it began at,
// the same entries in the same order, and a walk begun after the write
// reads the newer run first.
func TestEvaluationHistoryAcrossCommit(t *testing.T) {
	t.Parallel()
	for _, write := range []string{"unrelated", "matching"} {
		t.Run(write, func(t *testing.T) {
			t.Parallel()
			ctx := t.Context()
			store := overgodbtest.Open(t, t.TempDir())
			identity := modelrecipe.ProgramIdentity{
				Model:      planID(t, artifact.KindModel, "walked model"),
				Definition: planID(t, artifact.KindModelDefinition, "walked definition"),
				Recipe:     planID(t, artifact.KindRecipe, "walked recipe"),
			}
			other := identity
			other.Recipe = planID(t, artifact.KindRecipe, "another recipe")
			testcheck.Must(store.Commit(ctx, artifact.Batch{Key: "fixture/walked", Artifacts: []artifact.Descriptor{
				{ID: identity.Model}, {ID: identity.Definition}, {ID: identity.Recipe}, {ID: other.Recipe},
			}}))(t)
			environment := planEnvironment(t, "walked")
			source := testcheck.Must(json.Marshal(exactFixture()))(t)
			compile := func(identity modelrecipe.ProgramIdentity, commit string) (*Campaign, CompiledSuite) {
				campaign := testcheck.Must(newCampaign(store, &observedRuntime{}, identity, environment, commit, LifecycleIsolated))(t)
				return campaign, testcheck.Must(CompileSuite(source, campaign.Authorities()))(t)
			}
			campaign, suite := compile(identity, runtimeLedgerCommit)
			first := testcheck.Must(campaign.Evaluate(ctx, suite))(t)
			// The newest run is the other recipe's: the walk's first page,
			// bounded to one run, holds nothing it keeps.
			otherCampaign, otherSuite := compile(other, runtimeLedgerCommit)
			testcheck.Must(otherCampaign.Evaluate(ctx, otherSuite))(t)
			// The matching write runs the campaign's model and recipe at
			// another commit, a plan of its own the walk also follows.
			later, laterSuite := compile(identity, strings.Repeat("1", 40))
			suites := []CompiledSuite{suite, laterSuite}
			want := testcheck.Must(campaign.History(ctx, suites, 1))(t)
			if len(want) != 1 || want[0].Run != first.Run {
				t.Fatalf("history before the walk = %+v, want the run %s", want, first.Run)
			}
			expect := first.Run
			walk, wrote := overgodbtest.CommitDuringWalk(t, func(ctx context.Context) {
				if write == "unrelated" {
					testcheck.Must(store.Commit(ctx, artifact.Batch{Key: "fixture/unrelated", Artifacts: []artifact.Descriptor{
						{ID: planID(t, artifact.KindDataset, "unrelated")},
					}}))(t)
					return
				}
				expect = testcheck.Must(later.Evaluate(ctx, laterSuite))(t).Run
			})
			walked, err := campaign.History(walk, suites, 1)
			if !wrote() {
				t.Fatal("the walk made fewer than two store reads")
			}
			if err != nil {
				t.Fatalf("history across a commit: %v", err)
			}
			if !slices.EqualFunc(walked, want, func(left, right HistoryEntry) bool {
				return left.Run == right.Run && left.Evaluation == right.Evaluation
			}) {
				t.Fatalf("history across a commit = %+v, want the history at its head %+v", walked, want)
			}
			if write == "matching" && (!expect.Valid() || expect == first.Run) {
				t.Fatalf("the matching write published run %s beside %s", expect, first.Run)
			}
			if fresh := testcheck.Must(campaign.History(ctx, suites, 1))(t); len(fresh) != 1 || fresh[0].Run != expect {
				t.Fatalf("history after the walk = %+v, want the run %s", fresh, expect)
			}
		})
	}
}

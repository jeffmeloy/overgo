package evaluation

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"slices"
	"strings"
	"testing"
	"testing/synctest"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/modelrecipe"
	"overgo/internal/overgodb"
	"overgo/internal/overgodbtest"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
	"overgo/internal/sequencescore"
	"overgo/internal/testcheck"
)

// scoreChoicesAlone answers and scores a choice suite in a store of its own,
// where nothing has been answered before.
func scoreChoicesAlone(t *testing.T, ctx context.Context, scorer continuationScorer, suite MultipleChoiceSuite) ([]choiceObservation, float64, error) {
	t.Helper()
	store := testcheck.Must(overgodb.Open(t.TempDir()))(t)
	t.Cleanup(func() {
		if err := store.Close(); err != nil {
			t.Error(err)
		}
	})
	plan := Plan{body: planBody{
		ModelDefinition: planID(t, artifact.KindModelDefinition, "model"), RuntimeRecipe: planID(t, artifact.KindRecipe, "recipe"),
		Execution: planID(t, artifact.KindProfile, "execution"), CodeCommit: planTestCommit, Environment: planID(t, artifact.KindEvidence, "environment"),
	}}
	observations, _, accuracy, err := scoreMultipleChoice(ctx, store, plan, scorer, suite)
	return observations, accuracy, err
}

// choiceTally is a model that scores a case's candidates from a table by the
// case's prompt, and keeps each prompt it is put. Put the prompt stop, it
// fails, once.
type choiceTally struct {
	observedRuntime
	scores map[string][]sequencescore.Score
	asked  []string
	stop   string
}

var errTallyStopped = errors.New("the fixture model stopped")

func (tally *choiceTally) ScoreContinuations(_ context.Context, prompt string, _ []string) ([]sequencescore.Score, error) {
	if prompt == tally.stop {
		tally.stop = ""
		return nil, errTallyStopped
	}
	tally.asked = append(tally.asked, prompt)
	return slices.Clone(tally.scores[prompt]), nil
}

// TestScoringFixRunsNoCaseAgain holds an evaluation to answers written once.
//
// Two models answer a suite of two-candidate cases, one more than a record of
// answers holds. Scored by summed likelihood, the candidate model reads below
// the base, and the decision recorded against the base refuses it. The scorer
// is then changed, to the mean a token, and then the answer one case is
// scored against: each evaluation puts no case to either model again, reads
// the records of answers the first wrote and writes none, and scores them
// anew, and the decision against the base, now the base's reading under the
// new scorer, selects the candidate. The evidence of each evaluation names its
// run and its evaluation record and copies neither's measurements, and reads
// back with theirs.
//
// A model that stops part way keeps the answers it gave: the evaluation asked
// again puts it only the cases after them. A model that takes an hour a case is
// written down as one that answers at once, and an evaluation cancelled part
// way writes what it holds and, asked again, finishes from there.
func TestScoringFixRunsNoCaseAgain(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	store := overgodbtest.Open(t, t.TempDir())
	const cases = observedPending + 8
	suite := MultipleChoiceSuite{
		Kind: MultipleChoiceKind, Schema: "test/scoring-fix/v1", Source: "scoring-fix",
		Normalization: sequencescore.NormalizationSum, Aggregation: AggregationAccuracy,
	}
	// The base is right on every other case under either scorer. The candidate's
	// right answer is the longer one each time: likelier a token, and less likely summed.
	base, candidate := map[string][]sequencescore.Score{}, map[string][]sequencescore.Score{}
	for index := range cases {
		prompt := fmt.Sprintf("Question %d\nAnswer:", index)
		suite.Cases = append(suite.Cases, MultipleChoiceCase{Name: fmt.Sprintf("case-%02d", index), Prompt: prompt, Candidates: []string{" A", " B"}})
		base[prompt] = []sequencescore.Score{{LogProbability: -2, Tokens: 2}, {LogProbability: -3, Tokens: 1}}
		if index%2 == 1 {
			base[prompt][0].LogProbability = -8
		}
		candidate[prompt] = []sequencescore.Score{{LogProbability: -4, Tokens: 4}, {LogProbability: -3, Tokens: 1}}
	}
	environment := testcheck.Must(runrecord.NewEnvironment(runrecord.Environment{Host: "fixture", OS: "fixture", Arch: "fixture", Device: "fixture", Backend: "fixture", Driver: "fixture"}))(t)
	type model struct {
		tally      *choiceTally
		campaign   *Campaign
		definition recipe.Definition
	}
	served := func(name string, scores map[string][]sequencescore.Score) model {
		definition := publishSelectionModel(t, store, name, 4096)
		tally := &choiceTally{scores: scores}
		campaign := testcheck.Must(newCampaign(store, tally, modelrecipe.ProgramIdentity{
			Model: planID(t, artifact.KindModel, name+"-model"), Definition: planID(t, artifact.KindModelDefinition, name+"-definition"), Recipe: definition.ID,
		}, environment, runtimeLedgerCommit, LifecycleIsolated))(t)
		return model{tally, campaign, definition}
	}
	// evaluated evaluates the suite as it now stands, and returns the result with the records of answers the store then holds for it.
	evaluated := func(subject model) (CampaignResult, []artifact.ID, error) {
		source := testcheck.Must(json.Marshal(suite))(t)
		compiled := testcheck.Must(CompileSuite(source, subject.campaign.Authorities()))(t)
		result, evaluateErr := subject.campaign.Evaluate(ctx, compiled)
		asked := make([]askedChoice, len(suite.Cases))
		for index, testCase := range suite.Cases {
			asked[index] = askedChoice{Name: testCase.Name, Prompt: testCase.Prompt, Candidates: testCase.Candidates}
		}
		observed := testcheck.Must(compiled.Plan().observed(asked))(t)
		edges := testcheck.Must(store.Children(ctx, observed))(t)
		var records []artifact.ID
		for _, edge := range edges {
			if edge.Child.Kind() == artifact.KindOutput {
				records = append(records, edge.Child)
			}
		}
		return result, records, evaluateErr
	}
	accuracy := func(result CampaignResult) float64 {
		value, _, measured := admittedMetric(result.Metrics, "accuracy")
		if !measured {
			t.Fatalf("the evaluation measured %v, and no accuracy", result.Metrics)
		}
		return value
	}

	incumbent, challenger := served("incumbent", base), served("challenger", candidate)
	baseline, baseRecords, err := evaluated(incumbent)
	testcheck.NoError(t, err)
	first, records, err := evaluated(challenger)
	testcheck.NoError(t, err)
	if len(incumbent.tally.asked) != cases || len(challenger.tally.asked) != cases || len(records) != 2 || len(baseRecords) != 2 ||
		accuracy(baseline) != 0.5 || accuracy(first) != 0 {
		t.Fatalf("scored by summed likelihood the base reads %v and the candidate %v, having been put %d and %d cases and written %d and %d records of answers; want 0.5 and 0, %d cases each, and two records each",
			accuracy(baseline), accuracy(first), len(incumbent.tally.asked), len(challenger.tally.asked), len(baseRecords), len(records), cases)
	}
	if _, err := SelectServingRecipe(ctx, store, recipe.TaskInference, "accuracy", baseline.Evidence, []artifact.ID{first.Evidence}); err == nil || !strings.Contains(err.Error(), "meets the routing threshold") {
		t.Fatalf("a candidate below its base = %v, want it refused", err)
	}

	// The scorer changes, and then the answer one case is scored against.
	for _, fix := range []struct {
		name            string
		change          func()
		base, candidate float64
	}{
		{"scored by the mean a token", func() { suite.Normalization = sequencescore.NormalizationMean }, 0.5, 1},
		{"with one case's answer corrected", func() { suite.Cases[0].Answer = 1 }, float64(cases/2-1) / cases, float64(cases-1) / cases},
	} {
		fix.change()
		rebased, rebasedRecords, err := evaluated(incumbent)
		testcheck.NoError(t, err)
		rescored, rescoredRecords, err := evaluated(challenger)
		testcheck.NoError(t, err)
		if len(incumbent.tally.asked) != cases || len(challenger.tally.asked) != cases {
			t.Fatalf("%s, the models were put %d and %d more cases, want none", fix.name, len(incumbent.tally.asked)-cases, len(challenger.tally.asked)-cases)
		}
		if !slices.Equal(rebasedRecords, baseRecords) || !slices.Equal(rescoredRecords, records) || rescored.Report == first.Report {
			t.Fatalf("%s, the evaluations read records %v and %v of answers and reported %s; want the records the first evaluations wrote, %v and %v, and another report than %s",
				fix.name, rebasedRecords, rescoredRecords, rescored.Report, baseRecords, records, first.Report)
		}
		if accuracy(rebased) != fix.base || accuracy(rescored) != fix.candidate {
			t.Fatalf("%s the base reads %v and the candidate %v, want %v and %v", fix.name, accuracy(rebased), accuracy(rescored), fix.base, fix.candidate)
		}
		decision, err := SelectServingRecipe(ctx, store, recipe.TaskInference, "accuracy", rebased.Evidence, []artifact.ID{rescored.Evidence})
		if err != nil || decision.Selected != challenger.definition.ID || decision.Signal.ThresholdEvidence != rebased.Evidence || decision.Signal.QualityThreshold != fix.base {
			t.Fatalf("%s the decision against the base = (%s over a threshold of %v, %v), want the candidate's recipe %s over the base's reading %v",
				fix.name, decision.Selected, decision.Signal.QualityThreshold, err, challenger.definition.ID, fix.base)
		}
		// The evidence names its run and its evaluation record, and copies neither's measurements.
		content, found, err := artifact.ReadContent(ctx, store, rescored.Evidence)
		if err != nil || !found || bytes.Contains(content.Data, []byte(`"metrics"`)) || bytes.Contains(content.Data, []byte(`"phases"`)) {
			t.Fatalf("%s the evidence document is %s (found %t, %v), want it to copy no metric and no phase", fix.name, content.Data, found, err)
		}
		evidence, err := RequireEvaluationEvidence(ctx, store, rescored.Evidence)
		record, recordErr := runrecord.RequireEvaluation(ctx, store, rescored.Evaluation)
		if err != nil || recordErr != nil || !slices.Equal(evidence.Metrics, record.Metrics) || len(evidence.Phases) == 0 {
			t.Fatalf("%s the evidence reads back with metrics %v and phases %v (%v, %v), want its evaluation record's %v and its run's", fix.name, evidence.Metrics, evidence.Phases, err, recordErr, record.Metrics)
		}
	}

	// A model that stops keeps what it answered, past the last full record of answers too.
	const stopped = observedPending + 3
	interrupted := served("interrupted", candidate)
	interrupted.tally.stop = suite.Cases[stopped].Prompt
	if _, records, err := evaluated(interrupted); !errors.Is(err, errTallyStopped) || len(interrupted.tally.asked) != stopped || len(records) != 2 {
		t.Fatalf("a model that stops at case %d = %v, having answered %d cases in %d records; want its error, and each case it answered written down", stopped, err, len(interrupted.tally.asked), len(records))
	}
	resumed, _, err := evaluated(interrupted)
	if err != nil || len(interrupted.tally.asked) != cases || !slices.Equal(interrupted.tally.asked[stopped:], func() (rest []string) {
		for _, testCase := range suite.Cases[stopped:] {
			rest = append(rest, testCase.Prompt)
		}
		return rest
	}()) || accuracy(resumed) != float64(cases-1)/cases {
		t.Fatalf("asked again, the model was put %d cases in all and reads %v (%v); want the %d it had not answered and no other, and the candidate's reading", len(interrupted.tally.asked), accuracy(resumed), err, cases-stopped)
	}

	// A model that takes an hour over each case is written down as one that answers at once: what is written, and when,
	// is decided by what was answered, never by a clock. Cancelled as it answers a case, the evaluation writes every
	// answer it holds; asked again, it puts the model only the cases after them, and as it finishes writes the rest.
	synctest.Test(t, func(t *testing.T) {
		store := overgodbtest.Open(t, t.TempDir())
		definition := publishSelectionModel(t, store, "slow", 4096)
		slow := &slowTally{choiceTally: &choiceTally{scores: candidate}, pause: func() { time.Sleep(time.Hour) }}
		campaign := testcheck.Must(newCampaign(store, slow, modelrecipe.ProgramIdentity{
			Model: planID(t, artifact.KindModel, "slow-model"), Definition: planID(t, artifact.KindModelDefinition, "slow-definition"), Recipe: definition.ID,
		}, environment, runtimeLedgerCommit, LifecycleIsolated))(t)
		compiled := testcheck.Must(CompileSuite(testcheck.Must(json.Marshal(suite))(t), campaign.Authorities()))(t)
		asked := make([]askedChoice, len(suite.Cases))
		for index, testCase := range suite.Cases {
			asked[index] = askedChoice{Name: testCase.Name, Prompt: testCase.Prompt, Candidates: testCase.Candidates}
		}
		observed := testcheck.Must(compiled.Plan().observed(asked))(t)
		written := func() int {
			count := 0
			for _, edge := range testcheck.Must(store.Children(t.Context(), observed))(t) {
				if edge.Child.Kind() == artifact.KindOutput {
					count++
				}
			}
			return count
		}
		cancelled, cancel := context.WithCancel(t.Context())
		slow.cancel, slow.at = cancel, suite.Cases[stopped].Prompt
		if _, err := campaign.Evaluate(cancelled, compiled); !errors.Is(err, context.Canceled) || len(slow.asked) != stopped+1 || written() != 2 {
			t.Fatalf("cancelled at case %d, a slow model's evaluation = %v, having answered %d cases in %d records; want the cancellation, and the %d answers in a record of %d and one of the rest",
				stopped, err, len(slow.asked), written(), stopped+1, observedPending)
		}
		slow.cancel, slow.at = nil, ""
		if _, err := campaign.Evaluate(t.Context(), compiled); err != nil || len(slow.asked) != cases || written() != 3 {
			t.Fatalf("asked again, the slow model was put %d cases in all, in %d records (%v); want the %d after those it answered, and one record more", len(slow.asked), written(), err, cases-stopped-1)
		}
	})
}

// slowTally is a choice tally that pauses over each case, and cancels the evaluation as it answers the prompt at.
type slowTally struct {
	*choiceTally
	pause  func()
	cancel context.CancelFunc
	at     string
}

func (slow *slowTally) ScoreContinuations(ctx context.Context, prompt string, candidates []string) ([]sequencescore.Score, error) {
	slow.pause()
	if prompt == slow.at {
		slow.cancel()
	}
	return slow.choiceTally.ScoreContinuations(ctx, prompt, candidates)
}

// TestCaseOutcomesAreReadFromTheReportThatScoredThem reads whether each case
// of a stored reading was answered right, by the case's name, from the report
// the reading's run wrote. A choice is right when it selected the answer, and
// a tie that selected the answer is right only under a scorer that takes the
// first of tied candidates. A generated answer is right when it was accepted, an
// instruction-following prompt when every instruction it gave held strictly.
// A record the store does not hold names no outcome.
func TestCaseOutcomesAreReadFromTheReportThatScoredThem(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	store := overgodbtest.Open(t, t.TempDir())
	identity := modelrecipe.ProgramIdentity{
		Model: planID(t, artifact.KindModel, "outcomes model"), Definition: planID(t, artifact.KindModelDefinition, "outcomes definition"), Recipe: planID(t, artifact.KindRecipe, "outcomes recipe"),
	}
	if _, err := store.Commit(ctx, artifact.Batch{Key: "fixture/outcomes", Artifacts: []artifact.Descriptor{{ID: identity.Model}, {ID: identity.Definition}, {ID: identity.Recipe}}}); err != nil {
		t.Fatal(err)
	}
	environment := testcheck.Must(runrecord.NewEnvironment(runrecord.Environment{Host: "fixture", OS: "fixture", Arch: "fixture", Device: "fixture", Backend: "fixture", Driver: "fixture"}))(t)
	// The model scores the answer likelier on the right case, the other candidate on the wrong one, and the two alike on the tied one; it says "ok" to every prompt.
	tally := &choiceTally{scores: map[string][]sequencescore.Score{
		"right?": {{LogProbability: -1, Tokens: 1}, {LogProbability: -2, Tokens: 1}},
		"wrong?": {{LogProbability: -2, Tokens: 1}, {LogProbability: -1, Tokens: 1}},
		"tied?":  {{LogProbability: -1, Tokens: 1}, {LogProbability: -1, Tokens: 1}},
	}}
	campaign := testcheck.Must(newCampaign(store, tally, identity, environment, planTestCommit, LifecycleIsolated))(t)
	read := func(suite any) (map[string]bool, bool) {
		t.Helper()
		source := testcheck.Must(json.Marshal(suite))(t)
		compiled := testcheck.Must(CompileSuite(source, campaign.Authorities()))(t)
		result := testcheck.Must(campaign.Evaluate(ctx, compiled))(t)
		return testcheck.Must(CaseOutcomes(ctx, store, result.Evaluation))(t), true
	}
	choices := MultipleChoiceSuite{Kind: MultipleChoiceKind, Schema: "fixture/outcomes/v1", Source: "outcomes", Normalization: sequencescore.NormalizationSum, Aggregation: AggregationAccuracy, TieBreak: TieBreakFirst}
	for _, name := range []string{"right", "wrong", "tied"} {
		choices.Cases = append(choices.Cases, MultipleChoiceCase{Name: name, Prompt: name + "?", Candidates: []string{" A", " B"}})
	}
	if outcomes, read := read(choices); !read || !maps.Equal(outcomes, map[string]bool{"right": true, "wrong": false, "tied": true}) {
		t.Fatalf("a choice report scored with the first of tied candidates taken reads %v (%t), want the right and the tied case right and the wrong one wrong", outcomes, read)
	}
	choices.TieBreak = ""
	if outcomes, read := read(choices); !read || !maps.Equal(outcomes, map[string]bool{"right": true, "wrong": false, "tied": false}) {
		t.Fatalf("a choice report scored with a tie counted wrong reads %v (%t), want only the right case right", outcomes, read)
	}
	generated := GeneratedAnswerSuite{Kind: GeneratedAnswerKind, Schema: "fixture/v1", Source: "fixture/outcomes", Transforms: []string{TransformTrimSpace}, Cases: []GeneratedAnswerCase{
		{Name: "said", Prompt: "say ok", MaxTokens: 2, Answers: []string{"ok"}}, {Name: "unsaid", Prompt: "say no", MaxTokens: 2, Answers: []string{"no"}},
	}}
	if outcomes, read := read(generated); !read || !maps.Equal(outcomes, map[string]bool{"said": true, "unsaid": false}) {
		t.Fatalf("a generated-answer report reads %v (%t), want the accepted answer right and the other wrong", outcomes, read)
	}
	contains := func(word string) instructionRule {
		return instructionRule{Name: "contains " + word, Kind: ruleContainsAll, Values: []string{word}}
	}
	instructions := instructionRulesSuite{Kind: instructionRulesKind, Schema: "fixture/outcomes/v1", Source: "fixture/outcomes", Cases: []instructionRulesCase{
		{Name: "kept", Prompt: "say ok", MaxTokens: 2, Rules: []instructionRule{contains("ok")}},
		{Name: "broken", Prompt: "say ok and banana", MaxTokens: 2, Rules: []instructionRule{contains("ok"), contains("banana")}},
	}}
	if outcomes, read := read(instructions); !read || !maps.Equal(outcomes, map[string]bool{"kept": true, "broken": false}) {
		t.Fatalf("an instruction-rules report reads %v (%t), want the prompt whose every instruction held right and the other wrong", outcomes, read)
	}
	if outcomes, err := CaseOutcomes(ctx, store, planID(t, artifact.KindEvaluation, "absent")); err == nil {
		t.Fatalf("a record the store does not hold reads %v, want why it does not read", outcomes)
	}
}

// choiceRuntime is choiceJudge as a campaign's runtime: it scores no candidates.
type choiceRuntime struct{ choiceJudge }

func (choiceRuntime) ScoreContinuations(context.Context, string, []string) ([]sequencescore.Score, error) {
	return nil, errors.New("the fixture answers choices and scores no candidates")
}

// TestCaseScoresReadHowSureEachAnswerWas reads how well each case of a stored reading was answered, by the case's name:
// the probability a judge's answer to a question of choices gave the right one, kept beside it in the report, where
// whether it was right says less. A judge sure of the right letter scores 1, one even between the two letters 0.5
// though its answer is right, and one sure of the wrong letter 0; a generated answer with no choices scores 1 accepted
// and 0 refused. A record the store does not hold names no score.
func TestCaseScoresReadHowSureEachAnswerWas(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	store := overgodbtest.Open(t, t.TempDir())
	identity := modelrecipe.ProgramIdentity{
		Model: planID(t, artifact.KindModel, "scores model"), Definition: planID(t, artifact.KindModelDefinition, "scores definition"), Recipe: planID(t, artifact.KindRecipe, "scores recipe"),
	}
	testcheck.Must(store.Commit(ctx, artifact.Batch{Key: "fixture/scores", Artifacts: []artifact.Descriptor{{ID: identity.Model}, {ID: identity.Definition}, {ID: identity.Recipe}}}))(t)
	environment := testcheck.Must(runrecord.NewEnvironment(runrecord.Environment{Host: "fixture", OS: "fixture", Arch: "fixture", Device: "fixture", Backend: "fixture", Driver: "fixture"}))(t)
	read := func(runtime Runtime, suite GeneratedAnswerSuite) (map[string]float64, bool) {
		t.Helper()
		campaign := testcheck.Must(newCampaign(store, runtime, identity, environment, planTestCommit, LifecycleIsolated))(t)
		result := testcheck.Must(campaign.Evaluate(ctx, testcheck.Must(CompileSuite(testcheck.Must(json.Marshal(suite))(t), campaign.Authorities()))(t)))(t)
		return testcheck.Must(CaseScores(ctx, store, result.Evaluation))(t), true
	}
	choices := GeneratedAnswerSuite{Kind: GeneratedAnswerKind, Schema: "fixture/scores/v1", Source: "fixture/scores", Judge: "judge-a", Transforms: []string{TransformTrimSpace}}
	for _, name := range []string{"certain", "even", "mistaken"} {
		choices.Cases = append(choices.Cases, GeneratedAnswerCase{Name: name, Prompt: "is it " + name + "?", MaxTokens: 1, Answers: []string{"A"}, Choices: []string{"A", "B"}})
	}
	judge := choiceRuntime{choiceJudge{"judge-a", map[string]float64{"is it certain?": 1, "is it even?": 0.5, "is it mistaken?": 0}}}
	if scores, read := read(judge, choices); !read || !maps.Equal(scores, map[string]float64{"certain": 1, "even": 0.5, "mistaken": 0}) {
		t.Fatalf("a judge's answers to questions of choices score %v (%t), want its probability of each right letter", scores, read)
	}
	generated := GeneratedAnswerSuite{Kind: GeneratedAnswerKind, Schema: "fixture/v1", Source: "fixture/scores", Transforms: []string{TransformTrimSpace}, Cases: []GeneratedAnswerCase{
		{Name: "said", Prompt: "say ok", MaxTokens: 2, Answers: []string{"ok"}}, {Name: "unsaid", Prompt: "say no", MaxTokens: 2, Answers: []string{"no"}},
	}}
	if scores, read := read(&observedRuntime{}, generated); !read || !maps.Equal(scores, map[string]float64{"said": 1, "unsaid": 0}) {
		t.Fatalf("generated answers with no choices score %v (%t), want the accepted one 1 and the other 0", scores, read)
	}
	if scores, err := CaseScores(ctx, store, planID(t, artifact.KindEvaluation, "absent")); err == nil {
		t.Fatalf("a record the store does not hold scores %v, want why it does not read", scores)
	}
}

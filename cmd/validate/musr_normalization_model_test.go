package main

import (
	"context"
	"fmt"
	"math"
	"slices"
	"strings"
	"testing"
	"unicode/utf8"

	"overgo/internal/artifact"
	"overgo/internal/evaluation"
	"overgo/internal/overgodbtest"
	"overgo/internal/runrecord"
	"overgo/internal/sequencescore"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// musrRetainedScorer answers each case's continuations, once and in order, with the scores the fixture keeps for it,
// and refuses a request other than the case's.
type musrRetainedScorer struct {
	cases  []evaluation.MultipleChoiceCase
	scores [][]sequencescore.Score
	reads  int
}

func (s *musrRetainedScorer) ScoreContinuations(_ context.Context, prompt string, candidates []string) ([]sequencescore.Score, error) {
	if s.reads >= len(s.cases) {
		return nil, fmt.Errorf("MuSR: repeated acquisition")
	}
	c := s.cases[s.reads]
	if c.Prompt != prompt || !slices.Equal(c.Candidates, candidates) {
		return nil, fmt.Errorf("MuSR: retained request differs")
	}
	scores := slices.Clone(s.scores[s.reads])
	s.reads++
	return scores, nil
}

// TestMuSRNativeNormalizationAcceptance holds MuSR's character normalization to lm-eval's native acc_norm over a sample
// of the cases Qwen3.5-9B answered by likelihood (fixtures/validate/musr_normalization.json), read again without a
// model load. A candidate's log-likelihood is the token mean its report kept times its tokens; divided by the
// candidate's characters, which lm-eval counts without the space that joins it to the prompt, it selects in each case
// the candidate lm-eval selected, by a margin wider than the rounding of the kept mean. The grouped-choice evaluation
// over the sample asks each case once, keeps every score it was answered and scores the accuracy lm-eval's selections
// give, whether character normalization changed a case's selection from the token mean's or kept it.
func TestMuSRNativeNormalizationAcceptance(t *testing.T) {
	t.Parallel()
	var fixture struct {
		validateFixture
		Cases []struct {
			Name       string    `json:"name"`
			Prompt     string    `json:"prompt"`
			Candidates []string  `json:"candidates"`
			Answer     int       `json:"answer"`
			Tokens     []uint64  `json:"tokens"`
			Characters []uint64  `json:"characters"`
			Values     []float64 `json:"token_mean_log_likelihoods"`
			Prior      int       `json:"token_mean_selected"`
			Selected   int       `json:"character_selected"`
		} `json:"cases"`
	}
	readValidateFixture(t, "fixtures/validate/musr_normalization.json", "overgo/musr-normalization/v1", &fixture)
	suite := evaluation.GroupedChoiceSuite{Kind: evaluation.GroupedChoiceKind, Schema: "lm-eval/leaderboard-musr/v1.0", Source: "retained-musr-normalization", Normalization: sequencescore.NormalizationCharacters, TieBreak: evaluation.TieBreakFirst}
	scorer := &musrRetainedScorer{}
	groups, changed, correct := map[string]bool{}, 0, 0
	for _, c := range fixture.Cases {
		n := len(c.Candidates)
		if len(c.Tokens) != n || len(c.Characters) != n || len(c.Values) != n || c.Selected < 0 || c.Selected >= n {
			t.Fatalf("case %s keeps %d candidates and %d, %d and %d of their tokens, characters and means, and selects %d", c.Name, n, len(c.Tokens), len(c.Characters), len(c.Values), c.Selected)
		}
		scores := make([]sequencescore.Score, n)
		for j := range n {
			if uint64(utf8.RuneCountInString(strings.TrimPrefix(c.Candidates[j], " "))) != c.Characters[j] {
				t.Fatalf("case %s candidate %d counts %d characters, which lm-eval counts otherwise", c.Name, j, c.Characters[j])
			}
			scores[j] = sequencescore.Score{LogProbability: c.Values[j] * float64(c.Tokens[j]), Tokens: c.Tokens[j], Characters: c.Characters[j]}
		}
		selected, err := sequencescore.Select(scores, sequencescore.NormalizationCharacters)
		if err != nil || selected.Index != c.Selected {
			t.Fatalf("case %s native selection differs: %+v %v", c.Name, selected, err)
		}
		bounds := make([]float64, n)
		for j := range n {
			value := selected.Values[j]
			ulp := math.Abs(math.Nextafter(c.Values[j], math.Inf(1)) - c.Values[j])
			bounds[j] = 2*ulp*float64(c.Tokens[j])/float64(c.Characters[j]) + 2*math.Abs(math.Nextafter(value, math.Inf(1))-value)
		}
		for j := range n {
			if j != selected.Index && selected.Values[selected.Index]-bounds[selected.Index] <= selected.Values[j]+bounds[j] {
				t.Fatalf("case %s requires another measurement", c.Name)
			}
		}
		if selected.Index != c.Prior {
			changed++
		}
		if c.Selected == c.Answer {
			correct++
		}
		parts := strings.Split(c.Name, "/")
		if len(parts) != 4 {
			t.Fatal("MuSR group name differs")
		}
		groups[parts[2]] = true
		suite.Cases = append(suite.Cases, evaluation.DemonstratedChoice{Name: c.Name, Group: parts[2], Prompt: c.Prompt, Candidates: c.Candidates, CandidateCharacters: c.Characters, Answer: c.Answer})
		scorer.cases = append(scorer.cases, evaluation.MultipleChoiceCase{Name: c.Name, Prompt: c.Prompt, Candidates: c.Candidates, Answer: c.Answer})
		scorer.scores = append(scorer.scores, scores)
	}
	if changed == 0 || changed == len(fixture.Cases) {
		t.Fatalf("character normalization changes the selection of %d of the sample's %d cases; the sample keeps cases it changes and cases it keeps", changed, len(fixture.Cases))
	}
	compiled := testcheck.Must(evaluation.CompileGroupedChoice(suite))(t)
	// The temporary report exercises production scoring; these authorities are test fixtures, not a new model run.
	fixtureEnv := testcheck.Must(runrecord.CurrentEnvironment("host", "go"))(t)
	authorities := evaluation.ExactAuthorities{ModelDefinition: testutil.ArtifactID(t, artifact.KindModelDefinition, "MuSR retained-score fixture"), RuntimeRecipe: testutil.ArtifactID(t, artifact.KindRecipe, "MuSR retained-score fixture"), Environment: fixtureEnv, CodeCommit: "0123456789abcdef0123456789abcdef01234567", Execution: evaluation.ExecutionPolicy{Lifecycle: evaluation.LifecycleResident}}
	plan := testcheck.Must(evaluation.BindMultipleChoice(compiled.Choice, authorities))(t)
	store := overgodbtest.Open(t, t.TempDir())
	if _, err := store.Commit(t.Context(), artifact.Batch{Key: "musr/fixture-authorities", Artifacts: []artifact.Descriptor{{ID: authorities.ModelDefinition}, {ID: authorities.RuntimeRecipe}}}); err != nil {
		t.Fatal(err)
	}
	report := testcheck.Must(evaluation.EvaluateGroupedChoice(t.Context(), store, scorer, compiled, plan))(t)
	if accuracy := float64(correct) / float64(len(fixture.Cases)); len(report.Observations) != len(fixture.Cases) || len(report.Groups) != len(groups) || scorer.reads != len(fixture.Cases) || report.Accuracy != accuracy {
		t.Fatalf("reanalysis differs: cases=%d groups=%d reads=%d accuracy=%g, want %d cases in %d groups, each read once, and accuracy %g", len(report.Observations), len(report.Groups), scorer.reads, report.Accuracy, len(fixture.Cases), len(groups), accuracy)
	}
	for i, o := range report.Observations {
		if o.Selected != fixture.Cases[i].Selected || !slices.Equal(o.Scores, scorer.scores[i]) {
			t.Fatalf("case %s lost raw evidence", o.Name)
		}
	}
}

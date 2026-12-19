package evaluation

import (
	"context"
	"errors"
	"slices"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/runrecord"
	"overgo/internal/testcheck"
	"overgo/internal/tokenizer"
)

// layeredModel reads each byte as a token and answers with the digit after "n" in its prompt. Its layers hold one value
// a token, the token's own below the layer fact moves at; from there the last token holds the fact's digit, with the
// digit after "p" beside it at the layer mixed alone, where a change of the last token disturbs both.
type layeredModel struct {
	textOnlyRuntime
	moves, mixed int
	// probed counts the runs whose layer input was changed and those that left it as it was.
	probed, unchanged int
	fails             bool
}

func (*layeredModel) ContinuationTokens(prompt string, candidates []string, _ bool) ([]tokenizer.TokenID, [][]tokenizer.TokenID, error) {
	read := func(text string) (ids []tokenizer.TokenID) {
		for _, char := range []byte(text) {
			ids = append(ids, tokenizer.TokenID(char))
		}
		return ids
	}
	answers := make([][]tokenizer.TokenID, len(candidates))
	for index, candidate := range candidates {
		answers[index] = read(candidate)
	}
	return read(prompt), answers, nil
}

func (m *layeredModel) ProbeLayerLogits(_ context.Context, ids []tokenizer.TokenID, layer, last int, edit func([]float32) error) ([]float32, error) {
	if m.fails {
		return nil, errors.New("the layer cannot be probed")
	}
	fact, other := slices.Index(ids, 'n')+1, slices.Index(ids, 'p')+1
	rows := make([]float32, len(ids))
	for index, id := range ids {
		rows[index] = float32(id)
	}
	tail := len(ids) - last
	const beside = 1000
	if layer >= m.moves {
		rows[tail] = rows[fact]
		if layer == m.mixed {
			rows[tail] += beside * rows[other]
		}
	}
	before := slices.Clone(rows)
	if err := edit(rows); err != nil {
		return nil, err
	}
	if slices.Equal(before, rows) {
		m.unchanged++
	} else {
		m.probed++
	}
	// Below the move the answer is read where the fact is, and from it on where the fact was moved to.
	answer := rows[fact]
	if layer >= m.moves {
		answer = rows[tail]
		if layer == m.mixed {
			answer -= beside * before[other]
		}
	}
	logits := make([]float32, 256)
	if at := int(answer); at >= 0 && at < len(logits) {
		logits[at] = 1
	}
	return logits, nil
}

// attributionFixture is a suite of families whose prompts hold a fact after "n" and another number after "p".
func attributionFixture(layers ...int) ResponseAttributionSuite {
	suite := ResponseAttributionSuite{Kind: ResponseAttributionKind, Schema: "fixture/v1", Source: "fixture", Layers: layers}
	for _, family := range []string{"a", "b", "c", "d", "e"} {
		suite.Cases = append(suite.Cases, ResponseAttributionCase{Name: family + "/original", Group: family, Prompt: family + " n1 p7 ?", Answer: "x1",
			Edited: family + " n2 p7 ?", EditedAnswer: "x2", Control: family + " n1 p8 ?"})
	}
	return suite
}

// TestResponseAttributionUsesMatchedPrefixesAndProtectedControls holds an account of which activations an answer rests on
// to a model whose fact is known to move: below the layer it moves at, putting the fact token's activations back into
// the edited prompt brings the right answer back and the answer token's does nothing, and from that layer on the other
// way about. Where the answer token also holds another number, the same change brings the answer back and loses every
// protected one, and is told harmful. Each case's three prompts are one sequence but for the tokens each changes, and a
// case that is not is refused. The record counts the changes as neutral, so it is no reading of the model's quality.
func TestResponseAttributionUsesMatchedPrefixesAndProtectedControls(t *testing.T) {
	t.Parallel()
	const moves, mixed = 3, 5
	model := &layeredModel{moves: moves, mixed: mixed}
	campaign, store := fixtureCampaign(t, "attribution", model)
	layers := []int{1, 2, 3, 4, 5}
	suite := attributionFixture(layers...)
	result := testcheck.Must(campaign.Evaluate(t.Context(), campaignSuite(t, campaign, suite)))(t)
	report := testcheck.Must(artifact.RequireJSON[ResponseAttributionReport](t.Context(), store, responseAttributionReportContract, result.Report))(t)
	if len(report.Changes) != 2*len(layers) {
		t.Fatalf("the account holds %d changes, want each of %d layers at both scopes", len(report.Changes), len(layers))
	}
	for _, change := range report.Changes {
		wins, protected, outcome := uint64(0), uint64(0), AttributionUnresolved
		switch moved := change.Layer >= moves; {
		case change.Scope == AttributionAtFact && !moved, change.Scope == AttributionAtAnswer && moved && change.Layer != mixed:
			wins, outcome = uint64(len(suite.Cases)), AttributionHelped
		case change.Scope == AttributionAtAnswer && change.Layer == mixed:
			wins, protected, outcome = uint64(len(suite.Cases)), uint64(len(suite.Cases)), AttributionHarmed
		}
		if change.Outcome != outcome || change.Wins != wins || change.Losses != 0 || change.ProtectedLosses != protected || change.Families != len(suite.Cases) || len(change.Cases) != len(suite.Cases) {
			t.Errorf("layer %d at the %s %s: %d right answers back, %d lost, %d protected lost over %d families; want %s, %d, 0 and %d", change.Layer, change.Scope,
				change.Outcome, change.Wins, change.Losses, change.ProtectedLosses, change.Families, outcome, wins, protected)
		}
		for _, seen := range change.Cases {
			if seen.Before >= 0 || seen.ProtectedBefore <= 0 {
				t.Errorf("layer %d at the %s: case %s leads its right answer by %v edited and %v protected before any change", change.Layer, change.Scope, seen.Name, seen.Before, seen.ProtectedBefore)
			}
		}
	}

	evaluated := testcheck.Must(runrecord.RequireEvaluation(t.Context(), store, result.Evaluation))(t)
	for _, metric := range evaluated.Metrics {
		if metric.Direction != runrecord.DirectionNeutral || metric.Unit != "count" {
			t.Errorf("the record keeps %+v, want each outcome counted and neutral", metric)
		}
	}
	index := LatestEvidence(t.Context(), store, map[artifact.ID]string{evaluated.Dataset: "attribution"}, 0, nil)
	if read := index.EvaluationsByRecipe[evaluated.Recipe]; len(read) != 0 || len(index.Unread) != 0 {
		t.Errorf("the account is indexed as %d readings of the model (%v unread), want none", len(read), index.Unread)
	}

	// One protected answer lost is no harm beyond chance, and keeps a change that brought every answer back from helping.
	disturbed := AttributedChange{Layer: 1, Scope: AttributionAtFact}
	for index, testCase := range suite.Cases {
		seen := attributedCase{Name: testCase.Name, Before: -1, After: 1, ProtectedBefore: 1, ProtectedAfter: 1}
		if index == 0 {
			seen.ProtectedAfter = -1
		}
		disturbed.Cases = append(disturbed.Cases, seen)
	}
	if disturbed.read(suite.Cases); disturbed.Outcome != AttributionUnresolved || disturbed.Wins != uint64(len(suite.Cases)) || disturbed.ProtectedLosses != 1 {
		t.Errorf("a change that brought %d answers back and lost %d protected one reads %s, want it unresolved", disturbed.Wins, disturbed.ProtectedLosses, disturbed.Outcome)
	}

	// Too few families show nothing beyond chance, whatever each shows.
	few := attributionFixture(1)
	few.Cases = few.Cases[:4]
	result = testcheck.Must(campaign.Evaluate(t.Context(), campaignSuite(t, campaign, few)))(t)
	report = testcheck.Must(artifact.RequireJSON[ResponseAttributionReport](t.Context(), store, responseAttributionReportContract, result.Report))(t)
	if change := report.Changes[0]; change.Wins != 4 || change.Outcome != AttributionUnresolved {
		t.Errorf("four families of four right answers back read %s, want it unresolved", change.Outcome)
	}

	for name, change := range map[string]func(*ResponseAttributionCase){
		"a longer edited prompt":                    func(c *ResponseAttributionCase) { c.Edited += "?" },
		"a longer control prompt":                   func(c *ResponseAttributionCase) { c.Control += "?" },
		"answers that part before their last token": func(c *ResponseAttributionCase) { c.EditedAnswer = "y2" },
		"answers of other lengths":                  func(c *ResponseAttributionCase) { c.EditedAnswer = "x22" },
		"a control that changes the fact":           func(c *ResponseAttributionCase) { c.Control = strings.Replace(c.Prompt, "n1", "n3", 1) },
	} {
		unmatched := attributionFixture(1)
		change(&unmatched.Cases[0])
		runs := model.probed + model.unchanged
		if _, err := campaign.Evaluate(t.Context(), campaignSuite(t, campaign, unmatched)); err == nil || model.probed+model.unchanged != runs {
			t.Errorf("a case with %s was probed %d times (%v), want it refused first", name, model.probed+model.unchanged-runs, err)
		}
	}
	for name, change := range map[string]func(*ResponseAttributionSuite){
		"no layer":                 func(s *ResponseAttributionSuite) { s.Layers = nil },
		"the first layer":          func(s *ResponseAttributionSuite) { s.Layers = []int{0, 1} },
		"a layer twice":            func(s *ResponseAttributionSuite) { s.Layers = []int{1, 1} },
		"no case":                  func(s *ResponseAttributionSuite) { s.Cases = nil },
		"a case twice":             func(s *ResponseAttributionSuite) { s.Cases = append(s.Cases, s.Cases[0]) },
		"a case of no family":      func(s *ResponseAttributionSuite) { s.Cases[0].Group = "" },
		"an edit that keeps all":   func(s *ResponseAttributionSuite) { s.Cases[0].Edited = s.Cases[0].Prompt },
		"a control that keeps all": func(s *ResponseAttributionSuite) { s.Cases[0].Control = s.Cases[0].Prompt },
		"one answer for both":      func(s *ResponseAttributionSuite) { s.Cases[0].EditedAnswer = s.Cases[0].Answer },
	} {
		refused := attributionFixture(1)
		change(&refused)
		if _, err := compileResponseAttribution(refused); err == nil {
			t.Errorf("a suite with %s compiled", name)
		}
	}
	model.fails = true
	if _, err := campaign.Evaluate(t.Context(), campaignSuite(t, campaign, attributionFixture(2))); err == nil {
		t.Error("a layer that cannot be probed was accounted for")
	}
	textOnly, _ := fixtureCampaign(t, "no layers", textOnlyRuntime{})
	if _, err := textOnly.Evaluate(t.Context(), campaignSuite(t, textOnly, suite)); err == nil {
		t.Error("a model whose layers cannot be probed was evaluated")
	}
}

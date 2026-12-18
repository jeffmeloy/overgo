package pilot

import (
	"errors"

	"overgo/internal/artifact"
	"overgo/internal/curation"
	"overgo/internal/evaluation"
	"overgo/internal/sequencescore"
)

// ContextSuite builds the native consumers from the same source-bound development triples.
// The continuation metric compares two exact strings without showing a choice list.
// Greedy generation sees the identical question. One token per decimal digit plus
// one for a stop lets the model complete either number or reveal an extra digit.
func ContextSuite(panel curation.ContextPanel, measure string) (any, error) {
	const schema = "overgo/context-lookup/v1"
	source := panel.ID
	panel.ID = artifact.ID{}
	if id, err := artifact.JSONID(artifact.KindProfile, panel); err != nil || id != source {
		return nil, errors.New("evaluation: context controls changed")
	}
	if measure == "retrieval" {
		if panel.Membership.Kind() != artifact.KindDatasetShard || len(panel.Cases) < 2 {
			return nil, errors.New("evaluation: retrieval needs a development gallery with distractors")
		}
		seen := map[string]bool{}
		var pairs []RetrievalPair
		for _, c := range panel.Cases {
			if c.Family == "" || seen[c.Family] || c.Question == "" || c.Original.Context == "" {
				return nil, errors.New("evaluation: missing or repeated retrieval family")
			}
			seen[c.Family] = true
			pairs = append(pairs, RetrievalPair{Family: c.Family, Query: c.Question, Text: c.Original.Context})
		}
		return pairs, nil
	}
	scored := evaluation.ProbabilityMassSuite{Kind: evaluation.ProbabilityMassKind, Schema: schema, Source: source.String(), Normalization: sequencescore.NormalizationSum}
	greedy := evaluation.GeneratedAnswerSuite{Kind: evaluation.GeneratedAnswerKind, Schema: schema, Source: source.String(), Transforms: []string{evaluation.TransformTrimSpace}}
	for _, c := range panel.Cases {
		for _, v := range []struct {
			role string
			curation.ContextVariant
		}{
			{"original", c.Original}, {"relevant", c.Relevant}, {"irrelevant", c.Irrelevant},
		} {
			name, prompt := c.Family+"/"+v.role, v.Context+"\n\n"+c.Question
			scored.Cases = append(scored.Cases, evaluation.ProbabilityMassCase{Name: name, Prompt: prompt, Candidates: []string{c.Original.Answer, c.Relevant.Answer}, Positive: []bool{v.Answer == c.Original.Answer, v.Answer == c.Relevant.Answer}})
			greedy.Cases = append(greedy.Cases, evaluation.GeneratedAnswerCase{Name: name, Prompt: prompt, MaxTokens: len(v.Answer) + 1, Answers: []string{v.Answer}, Group: c.Family})
		}
	}
	switch measure {
	case "continuation":
		return scored, scored.Validate()
	case "greedy":
		_, err := evaluation.CompileGeneratedAnswer(greedy)
		return greedy, err
	default:
		return nil, errors.New("evaluation: context measure must be continuation, greedy or retrieval")
	}
}

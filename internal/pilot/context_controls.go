package pilot

import (
	"errors"
	"slices"
	"strings"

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
		return nil, errors.Join(err, errors.New("evaluation: context controls changed"))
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
	if measure == "attribution" {
		return attributionSuite(panel, schema, source), nil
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
			if measure == "continuation" {
				scored.Cases = append(scored.Cases, evaluation.ProbabilityMassCase{Name: name, Prompt: prompt, Candidates: []string{c.Original.Answer, c.Relevant.Answer}, Positive: []bool{v.Answer == c.Original.Answer, v.Answer == c.Relevant.Answer}})
			} else {
				greedy.Cases = append(greedy.Cases, evaluation.GeneratedAnswerCase{Name: name, Prompt: prompt, MaxTokens: len(v.Answer) + 1, Answers: []string{v.Answer}, Group: c.Family})
			}
		}
	}
	switch measure {
	case "continuation":
		return scored, scored.Validate()
	case "recall":
		if _, err := memoryQuestions(&greedy, panel, nil); err != nil {
			return nil, err
		}
		return recallSuite(scored, greedy)
	case "greedy":
		_, err := evaluation.CompileGeneratedAnswer(greedy)
		return greedy, err
	default:
		return nil, errors.New("evaluation: context measure must be continuation, greedy, recall, retrieval or attribution")
	}
}

// attributionLayers are the layers an attribution suite changes the input of: every one after the first of a model of
// thirty-two blocks, as the panel's measured parent has.
const attributionLayers = 32

// attributionSuite asks, of each family's question, which activations its answer rests on: the original passage against
// the one that changes the asked number alone, protected by the one that changes the other number alone. Each case keeps
// the name its original question is asked by, so it is the same development input (ResearchInput).
func attributionSuite(panel curation.ContextPanel, schema string, source artifact.ID) evaluation.ResponseAttributionSuite {
	suite := evaluation.ResponseAttributionSuite{Kind: evaluation.ResponseAttributionKind, Schema: schema, Source: source.String()}
	for layer := 1; layer < attributionLayers; layer++ {
		suite.Layers = append(suite.Layers, layer)
	}
	for _, c := range panel.Cases {
		asking := func(v curation.ContextVariant) string { return v.Context + "\n\n" + c.Question }
		suite.Cases = append(suite.Cases, evaluation.ResponseAttributionCase{Name: c.Family + "/original", Group: c.Family, Prompt: asking(c.Original), Answer: c.Original.Answer,
			Edited: asking(c.Relevant), EditedAnswer: c.Relevant.Answer, Control: asking(c.Irrelevant)})
	}
	return suite
}

// recallSuite compares full decimal strings of equal width so that shorter
// numbers have no length advantage. An edit to the final digit alone cannot
// show that the preceding digits were recalled. Never display the choices.
func recallSuite(out evaluation.ProbabilityMassSuite, questions evaluation.GeneratedAnswerSuite) (evaluation.ProbabilityMassSuite, error) {
	byWidth := map[int][]string{}
	for _, q := range questions.Cases {
		if len(q.Answers) != 1 || len(q.Answers[0]) < 2 || strings.Trim(q.Answers[0], "0123456789") != "" {
			return out, errors.New("evaluation: expected one complete case number")
		}
		n := len(q.Answers[0])
		byWidth[n] = append(byWidth[n], q.Answers[0])
	}
	for n, values := range byWidth {
		slices.Sort(values)
		values = slices.Compact(values)
		if len(values) < 4 || values[0][:n-1] == values[len(values)-1][:n-1] {
			return out, errors.New("evaluation: recall needs unrelated equal-width case numbers and corrections")
		}
		byWidth[n] = values
	}
	for _, q := range questions.Cases {
		answer := q.Answers[0]
		choices := byWidth[len(answer)]
		right := make([]bool, len(choices))
		right[slices.Index(choices, answer)] = true
		out.Cases = append(out.Cases, evaluation.ProbabilityMassCase{Name: q.Name, Prompt: q.Prompt, Candidates: choices, Positive: right})
	}
	return out, out.Validate()
}

// memoryQuestions shares identical requests within a family. Only an actual
// retrieval result may add the retrieved role to the fixed controls.
func memoryQuestions(suite *evaluation.GeneratedAnswerSuite, panel curation.ContextPanel, selected []int) (map[string]string, error) {
	if len(panel.Cases) < 2 || selected != nil && len(selected) != len(panel.Cases) {
		return nil, errors.New("evaluation: missing memory families or retrieval results")
	}
	type request struct{ family, prompt, answer string }
	seen := make(map[request]string)
	cases := make(map[string]string)
	for _, c := range suite.Cases {
		cases[c.Name] = c.Name
		seen[request{c.Group, c.Prompt, c.Answers[0]}] = c.Name
	}
	for i, c := range panel.Cases {
		if c.Original.Answer == c.Relevant.Answer || c.Original.Answer != c.Irrelevant.Answer || len(c.Original.Answer) != len(c.Relevant.Answer) {
			return nil, errors.New("evaluation: inconsistent memory correction")
		}
		if selected != nil && (selected[i] < -1 || selected[i] >= len(panel.Cases)) {
			return nil, errors.New("evaluation: invalid retrieved document")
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
		if selected != nil {
			add("retrieved", selected[i])
		}
	}
	return cases, nil
}

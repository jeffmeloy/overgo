package evaluation

import (
	"context"
	"errors"

	"overgo/internal/artifact"
	"overgo/internal/curation"
	"overgo/internal/dataset"
)

type qualifiedRetrieval struct {
	environment artifact.ID
	controls    curation.ContextPanel
	selected    []int
	cost        RetrievalCost
	run         artifact.ID
}

// memoryControls shares an answer only within a family and only for an
// identical request and target. Rotate documents by one in membership
// order for the unrelated control. A tie supplies no document.
func (q QualifiedRelease) memoryControls(panel curation.ContextPanel, selected []int, cost RetrievalCost, build string) (GeneratedAnswerSuite, artifact.Content, error) {
	var empty GeneratedAnswerSuite
	if build == "" || cost.Elapsed <= 0 || cost.Calls < 0 || cost.Reused < 0 || len(selected) != len(panel.Cases) || len(selected) < 2 ||
		q.Handoff.Receipt.Kind() != artifact.KindEvidence || q.Handoff.Retrieval.Kind() != artifact.KindRun {
		return empty, artifact.Content{}, errors.New("evaluation: incomplete memory controls")
	}
	raw, err := ContextSuite(panel, "greedy")
	if err != nil {
		return empty, artifact.Content{}, err
	}
	suite := raw.(GeneratedAnswerSuite)
	type request struct{ family, prompt, answer string }
	seen := make(map[request]string)
	cases := make(map[string]string)
	for _, c := range suite.Cases {
		cases[c.Name] = c.Name
		seen[request{c.Group, c.Prompt, c.Answers[0]}] = c.Name
	}
	for i, c := range panel.Cases {
		if selected[i] < -1 || selected[i] >= len(panel.Cases) {
			return empty, artifact.Content{}, errors.New("evaluation: invalid retrieved document")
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
			suite.Cases = append(suite.Cases, GeneratedAnswerCase{Name: name, Group: c.Family, Prompt: prompt, MaxTokens: len(c.Original.Answer) + 1, Answers: []string{c.Original.Answer}})
			cases[name] = name
			seen[key] = name
		}
		add("native", -1)
		add("shuffled", (i+1)%len(panel.Cases))
		add("retrieved", selected[i])
	}
	// Gallery covers the whole text and image run. It cannot be divided
	// into per-question latency or charged again when a request is shared.
	profile, err := artifact.JSONContent(artifact.JSONContract(artifact.KindProfile, "overgo/memory-controls/v1"), struct {
		Handoff   artifact.ID       `json:"handoff"`
		Retrieval artifact.ID       `json:"retrieval"`
		Controls  artifact.ID       `json:"controls"`
		Build     string            `json:"build"`
		Gallery   RetrievalCost     `json:"gallery"`
		Selected  []int             `json:"selected"`
		Cases     map[string]string `json:"cases"`
	}{q.Handoff.Receipt, q.Handoff.Retrieval, panel.ID, build, cost, selected, cases})
	if err != nil {
		return empty, artifact.Content{}, err
	}
	suite.Schema = "overgo/memory-controls/v1"
	suite.Source = profile.Descriptor.ID.String()
	_, err = CompileGeneratedAnswer(suite)
	return suite, profile, err
}

// MemoryControls freezes the released development requests and their
// condition-to-answer mapping from the verified gallery, without model calls.
func (q QualifiedRelease) MemoryControls(ctx context.Context, store artifact.Repository, build string) (GeneratedAnswerSuite, error) {
	current, err := dataset.CurrentHandoff(ctx, store)
	g := q.gallery
	if err != nil || current == nil || *current != q.Handoff || current.Retrieval != g.run {
		return GeneratedAnswerSuite{}, errors.Join(err, errors.New("evaluation: memory controls require the current retrieval run"))
	}
	suite, profile, err := q.memoryControls(g.controls, g.selected, g.cost, build)
	if err != nil {
		return GeneratedAnswerSuite{}, err
	}
	id := profile.Descriptor.ID
	_, err = artifact.Publish(ctx, store, artifact.Batch{Key: "evaluation/memory-controls/" + id.String(), Contents: []artifact.Content{profile}, Lineage: artifact.DependencyLineage(id, current.Receipt, current.Retrieval)})
	return suite, err
}

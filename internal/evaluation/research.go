package evaluation

import (
	"fmt"
	"maps"
	"strings"
	"sync"

	"overgo/internal/artifact"
	"overgo/internal/dataset"
)

// ResearchIndex is the complete corpus for the search and media tools.
// A recording split for transcription keeps one group across all parts.
// Its document names are meeting/part, its sample offsets local to the part.
type ResearchIndex []dataset.SearchDocument

// ResearchSelection counts exclusions once, with the index taking priority
// when both the documents and the prompt reveal a graded term.
type ResearchSelection struct {
	Cases             []GeneratedAnswerCase
	Indexed, Prompted int
}

// Questions screens candidates before any arm runs. Even one term of a
// multiword answer in another recording's index or the question rules it out.
func (index ResearchIndex) Questions(candidates []GeneratedAnswerCase) (ResearchSelection, error) {
	terms := map[string]int{}
	meetings := map[string]bool{}
	for _, doc := range index {
		if err := doc.Validate(); err != nil {
			return ResearchSelection{}, err
		}
		id, _, _ := strings.Cut(doc.Name, "/")
		meetings[id] = true
		maps.Copy(terms, wordCounts(doc.Name+" "+doc.Title))
		for _, p := range doc.Passages {
			maps.Copy(terms, wordCounts(p.Label+" "+p.Text))
		}
	}
	var result ResearchSelection
candidate:
	for _, q := range candidates {
		if q.Group == "" || !meetings[q.Group] {
			return ResearchSelection{}, fmt.Errorf("evaluation: missing research meeting %q", q.Group)
		}
		prompt := wordCounts(q.Prompt)
		prompted := false
		for _, answer := range q.Answers {
			words := wordCounts(answer)
			if len(words) == 0 {
				return ResearchSelection{}, fmt.Errorf("evaluation: question %q has no graded term", q.Name)
			}
			for word := range words {
				if terms[word] != 0 {
					result.Indexed++
					continue candidate
				}
				prompted = prompted || prompt[word] != 0
			}
		}
		if prompted {
			result.Prompted++
			continue
		}
		result.Cases = append(result.Cases, q)
	}
	return result, nil
}

var cloneResearchIndex = sync.OnceValue(artifact.DeepCopy[ResearchIndex])

package evaluation

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math/rand/v2"
	"os"
	"slices"
	"strings"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/overgodb"
)

const (
	// TIFASource identifies the TIFA image question set.
	TIFASource         = "tifa-v1.0/image-questions"
	tifaSchema         = "overgo/tifa-v1.0-image-questions/v1"
	permutedTIFA       = "tifa-v1.0/permuted-questions"
	questionNameFormat = "%s/%s/%d"
	// tifaAnswerTokens is the generated length of an answer: its letter.
	tifaAnswerTokens = 1
	// TIFAMinimumChoices is the fewest answers a question offers.
	TIFAMinimumChoices = 2
	// TIFALetters letter the choices of a question, in the order the file gives them.
	TIFALetters = "ABCDEFGH"
)

// TIFAQuestion is one multiple-choice question about what a picture of a caption shows.
type TIFAQuestion struct {
	Question string   `json:"question"`
	Choices  []string `json:"choices"`
	Answer   string   `json:"answer"`
}

// TIFAItem is a caption from TIFA v1.0 and the questions that check whether a
// picture drawn from it shows what it says.
type TIFAItem struct {
	ID        string
	Caption   string
	Questions []TIFAQuestion
}

// TIFARow is one row of the TIFA question-answer file.
type TIFARow struct {
	Category string   `json:"element_type"`
	ID       string   `json:"id"`
	Caption  string   `json:"caption"`
	Question string   `json:"question"`
	Choices  []string `json:"choices"`
	Answer   string   `json:"answer"`
}

// PickTIFA reads the TIFA v1.0 question-answer file and picks count captions
// by seed, each with the questions the file holds for it, in the file's order.
// A caption none of whose questions is well formed is not a candidate.
func PickTIFA(path string, count int, seed uint64) ([]TIFAItem, error) {
	if count <= 0 {
		return nil, errors.New("evaluation: a TIFA suite draws at least one caption")
	}
	data, err := os.ReadFile(dataroot.ReadPath(path))
	if err != nil {
		return nil, err
	}
	var rows []TIFARow
	if err := json.Unmarshal(data, &rows); err != nil {
		return nil, fmt.Errorf("evaluation: read %s: %w", path, err)
	}
	return SelectTIFA(UsableTIFA(rows), path, count, seed)
}

// UsableTIFA groups well-formed questions by caption in input order.
func UsableTIFA(rows []TIFARow) []TIFAItem {
	var items []TIFAItem
	index := map[string]int{}
	for _, row := range rows {
		if strings.TrimSpace(row.ID) == "" || strings.TrimSpace(row.Caption) == "" || strings.TrimSpace(row.Question) == "" ||
			len(row.Choices) < TIFAMinimumChoices || len(row.Choices) > len(TIFALetters) || !slices.Contains(row.Choices, row.Answer) {
			continue
		}
		at, known := index[row.ID]
		if !known {
			at = len(items)
			index[row.ID] = at
			items = append(items, TIFAItem{ID: row.ID, Caption: row.Caption})
		}
		items[at].Questions = append(items[at].Questions, TIFAQuestion{Question: row.Question, Choices: row.Choices, Answer: row.Answer})
	}
	return items
}

// SelectTIFA shuffles items in place and returns the requested number of captions.
func SelectTIFA(items []TIFAItem, path string, count int, seed uint64) ([]TIFAItem, error) {
	if len(items) < count {
		return nil, fmt.Errorf("evaluation: %d usable captions in %s, fewer than the %d asked", len(items), path, count)
	}
	rng := rand.New(rand.NewPCG(seed, seed))
	rng.Shuffle(len(items), func(left, right int) { items[left], items[right] = items[right], items[left] })
	return items[:count], nil
}

// BuildTIFAQuestions builds the held-out suite that asks a judge about each
// picture drawn from a TIFA caption: one case for each question, naming the
// picture by its file name, which images maps the caption's identity to, and
// asking which choice, lettered in the file's order, the picture shows. The
// judge is named in the suite, since the score depends on it.
func BuildTIFAQuestions(items []TIFAItem, images map[string]string, judge string) (GeneratedAnswerSuite, error) {
	return buildPictureQuestions(TIFASource, tifaSchema, items, images, judge)
}

// BuildPermutedTIFAQuestions asks about the same pictures under a distinct
// protocol so the original, predominantly first-position keys remain readable.
func BuildPermutedTIFAQuestions(items []TIFAItem, images map[string]string, judge string) (GeneratedAnswerSuite, error) {
	ordered := slices.Clone(items)
	for i, item := range ordered {
		questions := slices.Clone(item.Questions)
		for j, q := range questions {
			questions[j].Choices = permutedChoices(fmt.Sprintf(questionNameFormat, permutedTIFA, item.ID, j), q.Choices)
		}
		ordered[i].Questions = questions
	}
	return buildPictureQuestions(permutedTIFA, tifaSchema, ordered, images, judge)
}

// permutedChoices orders positions by the SHA-256 of the case name and
// original index. Neither the key, the generator nor the image enters the order.
func permutedChoices(name string, choices []string) []string {
	type position struct{ rank, choice string }
	order := make([]position, len(choices))
	for i, choice := range choices {
		order[i] = position{artifact.SHA256Hex(fmt.Appendf(nil, "%s/%d", name, i)), choice}
	}
	slices.SortStableFunc(order, func(a, b position) int { return strings.Compare(a.rank, b.rank) })
	sorted := make([]string, len(order))
	for i, p := range order {
		sorted[i] = p.choice
	}
	return sorted
}

// buildPictureQuestions builds a suite of lettered questions about pictures
// drawn from captions, under the source and schema of the measure that asks
// them: TIFA's questions about what a caption named, or the questions of what
// text a picture was told to hold.
func buildPictureQuestions(source, schema string, items []TIFAItem, images map[string]string, judge string) (GeneratedAnswerSuite, error) {
	if strings.TrimSpace(judge) == "" {
		return GeneratedAnswerSuite{}, errors.New("evaluation: a suite of questions about pictures names its judge")
	}
	suite := GeneratedAnswerSuite{
		Kind: GeneratedAnswerKind, Schema: schema, Source: source, Judge: judge,
		Transforms: []string{TransformTrimSpace, transformLowercase},
	}
	cases, err := questionCases(source, MediaImage, items, images)
	suite.Cases = cases
	return suite, err
}

// questionCases are one case for each question about what each item's caption drew, a picture or a clip named by its
// file in drawn: the question's choices lettered, its answer the right one's letter, and the item its group, whose
// cases a soft share takes together.
func questionCases(source string, kind MediaKind, items []TIFAItem, drawn map[string]string) ([]GeneratedAnswerCase, error) {
	var cases []GeneratedAnswerCase
	for _, item := range items {
		name, found := drawn[item.ID]
		if !found {
			return nil, fmt.Errorf("evaluation: caption %s has no %s drawn", item.ID, kind)
		}
		for number, question := range item.Questions {
			var listing, letters []string
			for position, choice := range question.Choices {
				listing = append(listing, fmt.Sprintf("%c. %s", TIFALetters[position], choice))
				letters = append(letters, string(TIFALetters[position]))
			}
			cases = append(cases, GeneratedAnswerCase{
				Name:      fmt.Sprintf(questionNameFormat, source, item.ID, number),
				Prompt:    mediaPrompt(kind, name, fmt.Sprintf("%s\n%s\nAnswer with the letter only.", question.Question, strings.Join(listing, "\n"))),
				MaxTokens: tifaAnswerTokens,
				Answers:   []string{string(TIFALetters[slices.Index(question.Choices, question.Answer)])},
				Choices:   letters, Group: item.ID,
			})
		}
	}
	return cases, nil
}

// ExposedTIFA counts a caption as exposed as soon as its question dataset
// exists, even if judgment failed. Early datasets predate the Group field.
// A rejudgment, another generator or another question never spends it twice.
func ExposedTIFA(ctx context.Context, store overgodb.DocumentReader) (map[string]bool, error) {
	used := map[string]bool{}
	_, err := store.VisitDocuments(ctx, overgodb.DocumentQuery{Contracts: []artifact.DocumentContract{generatedAnswerDatasetContract}, Order: overgodb.DocumentOldestFirst}, func(v overgodb.DocumentView) error {
		var cases []struct{ Name, Group string }
		if err := json.Unmarshal(v.Content.Data, &cases); err != nil {
			return err
		}
		for _, c := range cases {
			for _, source := range []string{TIFASource, permutedTIFA} {
				suffix, ok := strings.CutPrefix(c.Name, source+"/")
				if !ok {
					continue
				}
				id, _, ok := strings.Cut(suffix, "/")
				if !ok || id == "" || c.Group != "" && c.Group != id {
					return fmt.Errorf("evaluation: inconsistent TIFA family in %s", v.Content.Descriptor.ID)
				}
				if !strings.HasPrefix(id, "composed_") {
					used[id] = true
				}
			}
		}
		return nil
	})
	return used, err
}

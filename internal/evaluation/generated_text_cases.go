package evaluation

import (
	"crypto/sha256"
	_ "embed"
	"fmt"
	"math/rand/v2"
	"slices"

	"overgo/internal/artifact"
	"overgo/internal/sequencescore"
)

// Hash the code that writes both the prompts and their keys.
//
//go:embed generated_text_cases.go
var textGeneratorSource []byte

// Odd lengths give a unique median. Doubling the comparisons from two to
// eight keeps counts and one-based positions within a single decimal digit.
var textLengths = [...]int{3, 5, 9}

type textTemplate struct {
	group, question string
	answer          func([]int) int
}

var textTemplates = [...]textTemplate{
	{"sum", "What is the units digit of the sum?", func(xs []int) int {
		total := 0
		for _, x := range xs {
			total += x
		}
		return total % 10
	}},
	{"even", "How many numbers are even?", func(xs []int) int {
		n := 0
		for _, x := range xs {
			if x%2 == 0 {
				n++
			}
		}
		return n
	}},
	{"minimum", "What is the position of the smallest number, counting from 1?", func(xs []int) int {
		return 1 + slices.Index(xs, slices.Min(xs))
	}},
	{"median", "What is the units digit of the median?", func(xs []int) int {
		sorted := slices.Sorted(slices.Values(xs))
		return sorted[len(xs)/2] % 10
	}},
	{"rises", "How many numbers are greater than their immediate predecessor? Ignore the first number.", func(xs []int) int {
		n := 0
		for i, x := range xs[1:] {
			if x > xs[i] {
				n++
			}
		}
		return n
	}},
}

// Split a template's shuffled deck of two-digit numbers in half. Even
// reordering the operands of a calibration question cannot make a scored
// instance. Each draw takes a distinct first operand from its half.
const textDraws = 90 / 2

func textDraw(model artifact.ID, length, index int, calibration bool) GroupedChoiceSuite {
	generator := sha256.Sum256(textGeneratorSource)
	level := sha256.Sum256(fmt.Appendf(nil, "length=%d", length))
	seed := sha256.Sum256(fmt.Appendf(nil, "%s/%x/%x", model, generator, level))
	part, start := "scored", textDraws
	if calibration {
		part, start = "calibration", 0
	}
	suite := GroupedChoiceSuite{
		Kind: GroupedChoiceKind, Schema: "overgo/generated-text/v1",
		Source:        fmt.Sprintf("generated-text/%x/%d/%s/%d", seed, length, part, index),
		Normalization: sequencescore.NormalizationSum,
	}
	for _, template := range textTemplates {
		deck := rand.New(rand.NewChaCha8(sha256.Sum256(fmt.Appendf(nil, "%x/%s", seed, template.group))))
		numbers := deck.Perm(2 * textDraws)[start : start+textDraws]
		numbers[0], numbers[index] = numbers[index], numbers[0]
		draw := rand.New(rand.NewChaCha8(sha256.Sum256(fmt.Appendf(nil, "%s/%s", suite.Source, template.group))))
		draw.Shuffle(len(numbers)-1, func(i, j int) { numbers[i+1], numbers[j+1] = numbers[j+1], numbers[i+1] })
		numbers = numbers[:length]
		for i := range numbers {
			numbers[i] += 10
		}
		suite.Cases = append(suite.Cases, DemonstratedChoice{
			Name: suite.Source + "/" + template.group, Group: template.group,
			Prompt:     fmt.Sprintf("List: %v\n%s\nAnswer: ", numbers, template.question),
			Candidates: []string{"0", "1", "2", "3", "4", "5", "6", "7", "8", "9"},
			Answer:     template.answer(numbers),
		})
	}
	return suite
}

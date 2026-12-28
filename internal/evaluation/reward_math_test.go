package evaluation

import (
	"errors"
	"slices"
	"strings"
	"testing"

	"overgo/internal/curation"
	"overgo/internal/testcheck"
)

func TestExactMathRewardAndInformativeGroupReport(t *testing.T) {
	t.Parallel()
	var pool mathPool
	add := func(problem, key string) { pool.add(mathStart+problem+mathEnd, key) }
	add("Compute 3 + 5.", "8")
	add("Compute  3 + 5.", "8.0")
	add("Compute 3 + 5.", "8")
	add("Compute 6 / 2.", "3")
	add("Compute 6 / 2.", "4")
	add("Missing", "")
	add("Missing", "1")
	add("Held  question", "5")
	add("Large", "18446744073709551617")
	pool.add("broken", "1")
	index := curation.NewIdentityIndex()
	testcheck.NoError(t, index.Add("MATH", testcheck.Must(curation.QuestionItem("Held question"))(t)))
	admit := func(p MathProblem) (bool, error) {
		item, err := curation.QuestionItem(p.Problem)
		return index.Match(item).Reference == "", err
	}
	counts, sample, err := pool.eligible(17, admit)
	testcheck.NoError(t, err)
	if counts != (MathCensus{Rows: 10, MalformedRows: 1, RepeatRows: 4, Distinct: 5, InvalidKey: 1, ConflictingKeys: 1, Held: 1, Eligible: 2}) || len(sample) != 2 {
		t.Fatalf("census %+v sample %+v", counts, sample)
	}
	again, replay, err := pool.eligible(17, admit)
	if err != nil || again != counts || !slices.Equal(replay, sample) {
		t.Fatal("seeded replay changed")
	}
	denied := errors.New("restricted source")
	if _, got, err := pool.eligible(17, func(MathProblem) (bool, error) { return false, denied }); !errors.Is(err, denied) || len(got) != 0 {
		t.Fatal("lost policy refusal")
	}
	for _, problem := range sample {
		switch problem.Problem {
		case "Large":
			if !problem.Correct("Answer: 18446744073709551617") || problem.Correct("Answer: 18446744073709551616") {
				t.Fatal("rounded a large integer")
			}
		case "Compute 3 + 5.":
			for _, answer := range []string{"steps\nAnswer: 8", "Answer: $8.00$", "\\boxed{8}", "Answer: \\boxed{\\frac{16}{2}}", "Answer: 008/01"} {
				if !problem.Correct(answer) {
					t.Errorf("missed exact answer %q", answer)
				}
			}
			for _, answer := range []string{"", "8", "8%", "Answer: 8%", "Answer: 8kg", "Answer: 8 9", "Answer: 8\nwrong", "Answer: 8/0", "Answer: 8e100000000", "Answer: 8.0000000000000001", "Answer: \\boxed{8", "\\boxed{8} or 9", "Answer: " + strings.Repeat("0", 600) + "8"} {
				if problem.Correct(answer) {
					t.Errorf("accepted %q", answer)
				}
			}
			for _, group := range []struct {
				answers []string
				passed  int
				mixed   bool
			}{
				{[]string{"Answer: 8", "Answer: 16/2"}, 2, false},
				{[]string{"Answer: 8", "Answer: 7"}, 1, true},
				{[]string{"Answer: 9", "no answer"}, 0, false},
			} {
				var draws []SampledAnswer
				for _, answer := range group.answers {
					draws = append(draws, SampledAnswer{Text: answer})
				}
				scored := problem.Score(draws)
				if scored.Passed != group.passed || scored.Mixed() != group.mixed {
					t.Errorf("group %+v scored %+v", group, scored)
				}
			}
		default:
			t.Fatalf("unexpected problem %q", problem.Problem)
		}
	}
}

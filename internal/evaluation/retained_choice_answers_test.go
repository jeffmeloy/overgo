package evaluation

import (
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/sequencescore"
	"overgo/internal/testcheck"
)

// TestRetainedChoiceAnswersAreReadAsScored holds the generated-letter protocol's extractor to answers MiniCPM5-1B and
// Qwen 4B wrote to MMLU, MMLU-Pro, BBH and MuSR cases asked through their chat templates
// (fixtures/evaluation/retained_choice_answers.json). Each suite compiles and binds under the chat template with the
// method its answers were generated under; each answer is read as the option it was read as when it was scored, the
// first of its case's letters standing alone in it or none; and an answer that is another of its case's letters is
// read as that option. The answers are reused, so no model loads and no likelihood is relabeled.
func TestRetainedChoiceAnswersAreReadAsScored(t *testing.T) {
	t.Parallel()
	type suite struct {
		Name          string                      `json:"name"`
		Schema        string                      `json:"schema"`
		Source        string                      `json:"source"`
		Normalization sequencescore.Normalization `json:"normalization"`
		TieBreak      string                      `json:"tie_break"`
		Aggregation   string                      `json:"aggregation"`
		Method        string                      `json:"method"`
	}
	type answered struct {
		Suite string `json:"suite"`
		MultipleChoiceCase
		Raw      string `json:"raw"`
		Selected int    `json:"selected"`
	}
	var fixture struct {
		evaluationFixture
		Suites []suite    `json:"suites"`
		Cases  []answered `json:"cases"`
	}
	readEvaluationFixture(t, "fixtures/evaluation/retained_choice_answers.json", "overgo/retained-choice-answers/v1", &fixture)
	authorities := ExactAuthorities{ModelDefinition: planID(t, artifact.KindModelDefinition, "model"), RuntimeRecipe: planID(t, artifact.KindRecipe, "recipe"), Environment: planEnvironment(t, "environment"), CodeCommit: planTestCommit, Execution: ExecutionPolicy{Lifecycle: LifecycleResident, Prompting: PromptingChatTemplate}}
	for _, declared := range fixture.Suites {
		t.Run(declared.Name, func(t *testing.T) {
			var cases []answered
			choices := MultipleChoiceSuite{Kind: MultipleChoiceKind, Schema: declared.Schema, Source: declared.Source, Normalization: declared.Normalization, TieBreak: declared.TieBreak, Aggregation: declared.Aggregation}
			for _, c := range fixture.Cases {
				if c.Suite == declared.Name {
					cases = append(cases, c)
					choices.Cases = append(choices.Cases, c.MultipleChoiceCase)
				}
			}
			compiled := testcheck.Must(CompileMultipleChoice(choices))(t)
			if _, err := bindMultipleChoice(compiled, authorities, declared.Method); err != nil {
				t.Fatalf("the suite no longer binds under the chat template with the %s method: %v", declared.Method, err)
			}
			for _, c := range cases {
				read := testcheck.Must(scoreChoice(c.MultipleChoiceCase, choiceAnswer{Written: &ExactResult{Text: c.Raw}}, declared.Normalization))(t)
				if read.Selected != c.Selected || read.Raw != c.Raw || read.Answer != c.Answer {
					t.Errorf("%s's answer %q is read as option %d, and was scored as %d", c.Name, c.Raw, read.Selected, c.Selected)
				}
				letters := testcheck.Must(chatChoiceLetters(c.MultipleChoiceCase))(t)
				other := (max(c.Selected, 0) + 1) % len(letters)
				written := strings.TrimSpace(letters[other])
				if read := testcheck.Must(scoreChoice(c.MultipleChoiceCase, choiceAnswer{Written: &ExactResult{Text: written}}, declared.Normalization))(t); read.Selected != other {
					t.Errorf("%s's answer %q is read as option %d, want %d", c.Name, written, read.Selected, other)
				}
			}
		})
	}
}

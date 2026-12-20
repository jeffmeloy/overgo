package evaluation

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/overgodbtest"
	"overgo/internal/testcheck"
)

// tifaFile writes a question-answer file of captions with their questions, and
// one row of each kind a reader must skip.
func tifaFile(t *testing.T, captions int) string {
	t.Helper()
	var rows []TIFARow
	for caption := range captions {
		id := fmt.Sprintf("coco_%d", caption)
		rows = append(rows,
			TIFARow{ID: id, Caption: "caption " + id, Question: "is this a dog?", Choices: []string{"yes", "no"}, Answer: "yes"},
			TIFARow{ID: id, Caption: "caption " + id, Question: "what colour is it?", Choices: []string{"red", "blue", "green", "black"}, Answer: "green"})
	}
	rows = append(rows,
		TIFARow{ID: "coco_bad", Caption: "bad", Question: "answer not offered?", Choices: []string{"yes", "no"}, Answer: "maybe"},
		TIFARow{ID: "coco_bad", Caption: "bad", Question: "one choice?", Choices: []string{"yes"}, Answer: "yes"})
	data := testcheck.Must(json.Marshal(rows))(t)
	path := filepath.Join(t.TempDir(), "questions.json")
	testcheck.NoError(t, os.WriteFile(path, data, 0o600))
	return path
}

// TestTIFAQuestionsAskAboutThePictureOfEachCaption holds the suite to its
// construction: the captions are picked by seed from those with a well-formed
// question, each question is a case naming the picture by its digest and
// lettering its choices in order, and the right answer is the letter of the
// choice the file gives.
func TestTIFAQuestionsAskAboutThePictureOfEachCaption(t *testing.T) {
	t.Parallel()
	path := tifaFile(t, 8)
	items := testcheck.Must(PickTIFA(path, 3, 17))(t)
	again, _ := PickTIFA(path, 3, 17)
	if len(items) != 3 || fmt.Sprint(items) != fmt.Sprint(again) {
		t.Fatalf("the same seed picked %v and then %v", items, again)
	}
	images := map[string]string{}
	for _, item := range items {
		if item.ID == "coco_bad" || len(item.Questions) != 2 {
			t.Fatalf("picked %+v, which is no well-formed caption of two questions", item)
		}
		images[item.ID] = strings.Repeat("a", 64) + imageExtension
	}
	suite := testcheck.Must(BuildTIFAQuestions(items, images, "judge-a"))(t)
	if _, err := CompileGeneratedAnswer(suite); err != nil || suite.Judge != "judge-a" || len(suite.Cases) != 6 {
		t.Fatalf("suite = %d cases judged by %q (%v), want 6 cases judged by judge-a that compile", len(suite.Cases), suite.Judge, err)
	}
	kind, name, question, ok := ParseMediaPrompt(suite.Cases[1].Prompt)
	if !ok || kind != MediaImage || name != strings.Repeat("a", 64)+imageExtension ||
		!strings.Contains(question, "A. red\nB. blue\nC. green\nD. black") || suite.Cases[1].Answers[0] != "C" || suite.Cases[0].Answers[0] != "A" {
		t.Fatalf("second case = %q answering %v", suite.Cases[1].Prompt, suite.Cases[1].Answers)
	}
	if _, err := BuildTIFAQuestions(items, map[string]string{}, "judge-a"); err == nil {
		t.Fatal("a suite was built for captions with no picture")
	}
	if _, err := BuildTIFAQuestions(items, images, ""); err == nil {
		t.Fatal("a suite was built with no judge named")
	}
	if _, err := PickTIFA(path, 99, 17); err == nil {
		t.Fatal("more captions than the file holds were picked")
	}

	// Sorting the four original positions of coco_1/1 by the digest of
	// their case name and index gives 2, 1, 0, 3 regardless of the key.
	item := TIFAItem{ID: "coco_1", Questions: []TIFAQuestion{
		{Question: "a cat?", Choices: []string{"yes", "no"}, Answer: "yes"},
		{Question: "colour?", Choices: []string{"red", "blue", "green", "black"}, Answer: "green"},
	}}
	for _, known := range []struct{ image, answer, letter string }{{"first", "green", "A"}, {"second", "red", "C"}} {
		item.Questions[1].Answer = known.answer
		cases := testcheck.Must(questionCases("tifa-v1.0/permuted-questions", MediaImage, []TIFAItem{item}, map[string]string{item.ID: known.image}))(t)
		_, picture, prompt, _ := ParseMediaPrompt(cases[1].Prompt)
		if picture != known.image || prompt != "colour?\nA. green\nB. blue\nC. red\nD. black\nAnswer with the letter only." || cases[1].Answers[0] != known.letter {
			t.Fatalf("got %q with key %v, want the same order and key %s for %s", cases[1].Prompt, cases[1].Answers, known.letter, known.answer)
		}
	}
	if item.Questions[1].Choices[0] != "red" {
		t.Fatal("permuting choices changed the original panel")
	}
}

type judgedGenerator struct {
	exactGenerator
	judge string
}

func (g judgedGenerator) Judge() string { return g.judge }

// TestAJudgedSuiteIsAnsweredOnlyByItsJudge holds the generated-answer suite to
// the judge it names: a runtime answering as another judge, or as none, is
// refused, and one answering as the named judge is scored.
func TestAJudgedSuiteIsAnsweredOnlyByItsJudge(t *testing.T) {
	t.Parallel()
	suite := GeneratedAnswerSuite{
		Kind: GeneratedAnswerKind, Schema: "fixture/v1", Source: "fixture", Judge: "judge-a", Transforms: []string{TransformTrimSpace},
		Cases: []GeneratedAnswerCase{{Name: "case", Prompt: "prompt", MaxTokens: 1, Answers: []string{"A"}}},
	}
	compiled := testcheck.Must(CompileGeneratedAnswer(suite))(t)
	plan := testcheck.Must(BindGeneratedAnswer(compiled, ExactAuthorities{
		ModelDefinition: planID(t, artifact.KindModelDefinition, "model"), RuntimeRecipe: planID(t, artifact.KindRecipe, "recipe"),
		CodeCommit: planTestCommit, Environment: planEnvironment(t, "environment"),
		Execution: ExecutionPolicy{Lifecycle: LifecycleResident},
	}))(t)
	store := overgodbtest.Open(t, t.TempDir())
	publishPlanFixtureAuthorities(t, store, plan)
	answers := exactGenerator{pieces: []string{"A"}}
	if _, err := evaluateGeneratedAnswer(t.Context(), store, answers, compiled, plan); err == nil {
		t.Fatal("a runtime that is no judge answered a judged suite")
	}
	if _, err := evaluateGeneratedAnswer(t.Context(), store, judgedGenerator{answers, "judge-b"}, compiled, plan); err == nil {
		t.Fatal("a runtime answering as another judge answered the suite")
	}
	report, err := evaluateGeneratedAnswer(t.Context(), store, judgedGenerator{answers, "judge-a"}, compiled, plan)
	if err != nil || report.Accuracy != 1 {
		t.Fatalf("the named judge's report = %+v (%v), want accuracy 1", report, err)
	}
}

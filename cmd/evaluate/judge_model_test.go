//go:build modeltest

package main

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/evaluation"
	"overgo/internal/inference"
	"overgo/internal/jsonfile"
	"overgo/internal/overgodb"
	"overgo/internal/overgodbtest"
	"overgo/internal/runrecord"
	"overgo/internal/servingtest/activated"
	"overgo/internal/testcheck"
)

// calibration is the judge opened over the outputs written under a root, its answers kept in a store of the test's
// own.
type calibration struct {
	session *projectionSession
	answers *overgodb.Store
}

// openCalibration opens Qwen3.8-27B with its projector over the outputs under root, activated in a store of the test's
// own (openJudge), and its answers kept apart: their records name the judge's definition, recipes and model as their
// parents, which the store of the test's own holds as bare authorities.
func openCalibration(t *testing.T, ctx context.Context, roots dataroot.Roots, root string) calibration {
	t.Helper()
	judge := filepath.Join(roots.ResolveModelPath("Qwen3.8-27B-UD-Q6_K"), "Qwen3.8-27B-UD-Q6_K.gguf")
	return openJudge(t, ctx, roots, root, judge, filepath.Join(filepath.Dir(judge), "mmproj-BF16.gguf"))
}

// openJudge opens the model at path with the projector at projector as a judge over the outputs under root, as
// openCalibration opens Qwen3.8-27B, over a store of the test's own in which both are activated from their own files
// with the model config the model's own directory declares (activated.Inference): it had opened them through the activation
// of the live store the roots it was given name (store-pins/activated-store).
func openJudge(t *testing.T, ctx context.Context, _ dataroot.Roots, root, path, projector string) calibration {
	t.Helper()
	source := path
	if info := testcheck.Must(os.Stat(path))(t); !info.IsDir() {
		source = filepath.Dir(path)
	}
	judgeRoots, store := activated.Root(t)
	activated.Inference(t, store, path, projector, source)
	answers := overgodbtest.Open(t, t.TempDir())
	session := testcheck.Must(openProjectionInto(ctx, store, answers, manifest{Repository: judgeRoots.Store, CodeCommit: runrecord.RunningCommit()},
		modelRequest{Path: path, Projector: projector, MediaRoot: root}))(t)
	t.Cleanup(func() { testcheck.NoError(t, session.Close()) })
	authorities := session.campaign.Authorities()
	judged := testcheck.Must(readAnswerer(ctx, store, path))(t).media
	var parents []artifact.Descriptor
	for _, id := range []artifact.ID{authorities.ModelDefinition, authorities.RuntimeRecipe, session.model, judged.Model, judged.Recipe, judged.Projection} {
		if id.Valid() && !slices.ContainsFunc(parents, func(held artifact.Descriptor) bool { return held.ID == id }) {
			parents = append(parents, artifact.Descriptor{ID: id})
		}
	}
	testcheck.Must(answers.Commit(ctx, artifact.Batch{Key: "judge-calibration/authorities", Artifacts: parents}))(t)
	return calibration{session: session, answers: answers}
}

// runner is the judge's model, opened now where no question has opened it.
func (judge calibration) runner(t *testing.T) *inference.Runner {
	t.Helper()
	return testcheck.Must(judge.session.projected.answering())(t).(projectedModel).runner
}

// unchangedCalibration writes under root the first count outputs of a suite the judge is calibrated on, as they are,
// and returns the suite that asks its own questions of them (writeOutputVersions).
func unchangedCalibration(t *testing.T, ctx context.Context, ffmpeg string, roots dataroot.Roots, calibration evaluation.JudgeCalibration, root string, count int) evaluation.GeneratedAnswerSuite {
	t.Helper()
	var source evaluation.GeneratedAnswerSuite
	testcheck.NoError(t, jsonfile.DecodeStrict(filepath.Join(roots.Datasets, calibration.Suite), &source))
	return testcheck.Must(writeOutputVersions(ctx, ffmpeg, source, filepath.Join(roots.Datasets, calibration.Media), root, count, nil))(t).suite("", nil, nil)
}

// judgedAnswer is one case's answer: how many tokens the question was read as, the picture's among them, and the
// judge's probability of the right choice.
type judgedAnswer struct {
	prompt      int
	probability float64
}

// judged has the judge answer every case of suite and reads, by case, its probability of the right choice and the
// tokens it read the question as from the report the evaluation kept.
func (judge calibration) judged(t *testing.T, ctx context.Context, suite evaluation.GeneratedAnswerSuite) map[string]judgedAnswer {
	t.Helper()
	compiled := testcheck.Must(judge.session.campaign.CompileSuite(ctx, testcheck.Must(json.Marshal(suite))(t)))(t)
	result := testcheck.Must(judge.session.campaign.Evaluate(ctx, compiled))(t)
	evaluated := testcheck.Must(runrecord.RequireEvaluation(ctx, judge.answers, result.Evaluation))(t)
	bound := testcheck.Must(runrecord.RequireRun(ctx, judge.answers, evaluated.Run))(t)
	if len(bound.Outputs) != 1 {
		t.Fatalf("the evaluation of %s wrote %d reports, want one", suite.Source, len(bound.Outputs))
	}
	content, found, err := artifact.ReadContent(ctx, judge.answers, bound.Outputs[0])
	if err != nil || !found {
		t.Fatalf("the report of %s cannot be read: %v", suite.Source, err)
	}
	var report struct {
		Observations []struct {
			Name        string   `json:"name"`
			Probability *float64 `json:"probability"`
			Prompt      int      `json:"prompt_tokens"`
		} `json:"observations"`
	}
	testcheck.NoError(t, json.Unmarshal(content.Data, &report))
	answers := make(map[string]judgedAnswer, len(report.Observations))
	for _, observation := range report.Observations {
		if observation.Probability == nil {
			t.Fatalf("%s's answer to %s carries no probability", suite.Source, observation.Name)
		}
		answers[observation.Name] = judgedAnswer{probability: *observation.Probability, prompt: observation.Prompt}
	}
	if len(answers) != len(suite.Cases) {
		t.Fatalf("the report of %s answers %d of its %d cases", suite.Source, len(answers), len(suite.Cases))
	}
	return answers
}

// withLetteredChoices gives each case that has no choices the letters of the options its prompt offers, one a line
// as "A. yes", so it is scored by its choices and its answer carries the judge's probability of the right one.
func withLetteredChoices(suite evaluation.GeneratedAnswerSuite) evaluation.GeneratedAnswerSuite {
	cases := slices.Clone(suite.Cases)
	for index, testCase := range cases {
		if len(testCase.Choices) > 0 {
			continue
		}
		for line := range strings.Lines(testCase.Prompt) {
			letter, option, offered := strings.Cut(line, ". ")
			if offered && len(letter) == 1 && letter >= "A" && letter <= "Z" && strings.TrimSpace(option) != "" {
				cases[index].Choices = append(cases[index].Choices, letter)
			}
		}
	}
	suite.Cases = cases
	return suite
}

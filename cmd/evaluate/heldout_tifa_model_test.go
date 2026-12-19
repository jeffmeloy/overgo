//go:build modeltest

package main

import (
	"encoding/json"
	"os"
	"path/filepath"
	"reflect"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/evaluation"
	"overgo/internal/pilot"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
	"overgo/internal/strictjson"
	"overgo/internal/testcheck"
)

const (
	// heldoutTIFASelection is the sample of families no earlier picture, pilot or control was drawn from
	// (pilot.HeldoutTIFA), at heldoutTIFAFamilies families picked by heldoutTIFASeed and asked heldoutTIFAQuestions.
	heldoutTIFASelection = "profile:sha256:5842ea86171de7e3943965e6a8c4eba91cd7ae430b0a17a01c95e82192640457"
	heldoutTIFAFamilies  = 64
	heldoutTIFAQuestions = 402
	heldoutTIFASeed      = 17
)

// TestHeldoutTIFAReceiptCoversAllThreeGenerators holds the image models' held-out reading to the records the store
// exported of it and the render directories, drawing and asking nothing. Krea, SenseNova and native MOSS each drew the
// same fresh families once, at their recipe's own request, with no preset or changed setting, and one judge under one
// scorer answered every question of every family about each model's own pictures. The share each reading reports is the
// share of all its questions, a wrong or unread answer among them, so no failure left a denominator. Each record is held
// to the digest that names it and to the records it names.
func TestHeldoutTIFAReceiptCoversAllThreeGenerators(t *testing.T) {
	// The sample's control inputs name the checkout's own files.
	t.Chdir(testcheck.RepoRoot(t))
	roots := testcheck.Must(dataroot.Resolve())(t)
	sample := testcheck.Must(pilot.HeldoutTIFA(roots.Dataset("tifa_v1.0", "tifa_v1.0_question_answers.json"), roots, heldoutTIFAFamilies, heldoutTIFASeed))(t)
	if sample.Selection.String() != heldoutTIFASelection || sample.Cases != heldoutTIFAFamilies || sample.Questions != heldoutTIFAQuestions {
		t.Fatalf("the held-out sample is %s of %d families and %d questions, want %s of %d and %d",
			sample.Selection, sample.Cases, sample.Questions, heldoutTIFASelection, heldoutTIFAFamilies, heldoutTIFAQuestions)
	}
	read := func(name string, id artifact.ID) []byte {
		t.Helper()
		data := testcheck.Must(os.ReadFile(filepath.Join(roots.RoleRoot(dataroot.RoleExperiments), "heldout-tifa", sample.Selection.DigestHex()[:16], name+".json")))(t)
		if id.Valid() && artifact.SHA256Hex(data) != id.DigestHex() {
			t.Fatalf("%s is kept with the digest %s, not as %s", name, artifact.SHA256Hex(data), id)
		}
		return data
	}
	// judged is what the plan of each reading must share: who answered each picture's questions, and how they were scored.
	var judged judging
	for _, name := range []string{"krea-2-turbo", "sensenova", "moss-image-sft"} {
		directory := roots.Dataset("tifa_v1.0", name+"-heldout-5842ea86")
		drawn := testcheck.Must(readRender(directory))(t)
		if drawn.Task != recipe.TaskImageGen || len(drawn.Draws) != heldoutTIFAFamilies || len(drawn.Settings) != 0 || drawn.Preset != "" || drawn.Negative != "" || drawn.Development.Valid() {
			t.Errorf("%s drew %d pictures with settings %v, preset %q and negative %q; want each family once at the recipe's own request", name, len(drawn.Draws), drawn.Settings, drawn.Preset, drawn.Negative)
		}
		// A render keeps each picture under its request, which the suite names it by; the prompt asked says whose it is.
		pictured := map[string]string{}
		for name, picture := range drawn.Draws {
			var asked struct {
				Prompt string `json:"prompt"`
			}
			testcheck.NoError(t, json.Unmarshal(picture.Request, &asked))
			for _, item := range sample.Items {
				if item.Caption == asked.Prompt {
					pictured[item.ID] = name
				}
			}
		}
		var suite evaluation.GeneratedAnswerSuite
		testcheck.NoError(t, strictjson.DecodeBytes(testcheck.Must(os.ReadFile(directory+"-suite.json"))(t), &suite))
		if want := testcheck.Must(evaluation.BuildTIFAQuestions(sample.Items, pictured, suite.Judge))(t); !reflect.DeepEqual(suite, want) {
			t.Errorf("the suite of %s does not ask the sample's questions about the pictures it drew", filepath.Base(directory))
			continue
		}
		record := testcheck.Must(runrecord.ParseEvaluation(read(name+"-record", artifact.ID{})))(t)
		run := testcheck.Must(runrecord.ParseRun(read(name+"-run", record.Run)))(t)
		if record.Recipe != drawn.Recipe || run.Recipe != drawn.Recipe || run.Outcome != runrecord.OutcomeSucceeded || len(run.Inputs) == 0 || len(run.Outputs) != 1 {
			t.Errorf("the reading of %s is a %s run of %s with %d outputs, and %s drew the pictures", name, run.Outcome, run.Recipe, len(run.Outputs), drawn.Recipe)
			continue
		}
		var plan struct {
			Scorer artifact.ID `json:"scorer"`
			Media  struct {
				Inputs []evaluation.MediaInput `json:"inputs"`
			} `json:"media"`
		}
		testcheck.NoError(t, json.Unmarshal(read(name+"-plan", run.Inputs[0]), &plan))
		// A plan names the picture each question is about, by the run that drew it.
		pictures := map[artifact.ID]bool{}
		for _, input := range plan.Media.Inputs {
			pictures[input.Producer] = true
		}
		if err := judgedRender(record.ID, plan.Media.Inputs, plan.Scorer, drawn, &judged); err != nil || len(plan.Media.Inputs) != heldoutTIFAQuestions || len(pictures) != heldoutTIFAFamilies {
			t.Errorf("the reading of %s asks %d questions about %d pictures (%v), want %d about the %d it drew, by the judge and scorer of the others",
				name, len(plan.Media.Inputs), len(pictures), err, heldoutTIFAQuestions, heldoutTIFAFamilies)
		}
		var report evaluation.GeneratedAnswerReport
		testcheck.NoError(t, strictjson.DecodeBytes(read(name+"-report", run.Outputs[0]), &report))
		if report.Plan != run.Inputs[0] || len(report.Observations) != len(suite.Cases) {
			t.Errorf("the report of %s answers %d questions under %s, want all %d under %s", name, len(report.Observations), report.Plan, len(suite.Cases), run.Inputs[0])
			continue
		}
		right := 0
		for index, answered := range report.Observations {
			if question := suite.Cases[index]; answered.Name != question.Name || answered.Accepted != (answered.Scored == evaluation.NormalizeAnswer(question.Answers[0], suite.Transforms)) {
				t.Errorf("%s answered %s as %q and counts it right %t, asked %s", name, answered.Name, answered.Raw, answered.Accepted, question.Name)
			}
			if answered.Accepted {
				right++
			}
		}
		share := float64(right) / heldoutTIFAQuestions
		if report.Accuracy != share || len(record.Metrics) == 0 || record.Metrics[0].Value != share {
			t.Errorf("%s answered %d of %d questions right and reports %v, recorded as %+v", name, right, heldoutTIFAQuestions, report.Accuracy, record.Metrics)
		}
		t.Logf("%s: %d of %d questions right over %d families, %.4f, %s", name, right, heldoutTIFAQuestions, heldoutTIFAFamilies, share, record.ID)
	}
}

package main

import (
	"context"
	"encoding/json"
	"fmt"
	"image"
	"image/color"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/evaluation"
	"overgo/internal/inference"
	"overgo/internal/jsonfile"
	"overgo/internal/modelrecipe"
	"overgo/internal/overgodb"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
	"overgo/internal/tokenizer"
)

// blurBlindJudge is a judge answering about fixed media as itself whose answering alone stands in for its model: it
// binds a picture as the projection runtime does, answers "A" of every picture but a blurred one, and of a pair set side
// by side (evaluation.PairwiseMedium) the side a blurred version's picture is not on, sure of it, and counts the
// questions put to it.
type blurBlindJudge struct {
	projectionRuntime
	asked *int
}

// ChoiceTokens names letter A token 0 and letter B token 1.
func (blurBlindJudge) ChoiceTokens(choices []string) ([]tokenizer.TokenID, error) {
	return []tokenizer.TokenID{0, 1}[:len(choices)], nil
}

func (j blurBlindJudge) Generate(_ context.Context, prompt string, options inference.GenerateOptions) ([]tokenizer.TokenID, string, error) {
	*j.asked++
	_, reference, _, _ := evaluation.ParseMediaPrompt(prompt)
	path := filepath.ToSlash(j.files[reference].path)
	answer, logits := "A", []float32{2, 0}
	if strings.Contains(path, "/blurred/") && !strings.HasSuffix(path, ".preset-B.png") {
		answer, logits = "B", []float32{0, 2}
	}
	if options.OnPromptEvaluated != nil {
		options.OnPromptEvaluated(inference.PromptEvaluation{Tokens: 1})
	}
	return make([]tokenizer.TokenID, 2), answer, options.OnToken(inference.TokenEvent{Piece: answer, Logits: logits})
}

// calibrationJudge is a judge's store and identity the calibration tests ask as itself, a campaign of it kept as
// openProjectionInto keeps one (keepJudgedAnswers).
type calibrationJudge struct {
	store       *overgodb.Store
	identity    modelrecipe.ProgramIdentity
	projection  artifact.ID
	environment runrecord.Environment
}

func newCalibrationJudge(t *testing.T) calibrationJudge {
	t.Helper()
	judge := calibrationJudge{
		identity: modelrecipe.ProgramIdentity{Model: testutil.ArtifactID(t, artifact.KindModel, "judge-model"),
			Definition: testutil.ArtifactID(t, artifact.KindModelDefinition, "judge-definition"), Recipe: testutil.ArtifactID(t, artifact.KindRecipe, "judge-recipe")},
		projection:  testutil.ArtifactID(t, artifact.KindRecipe, "judge-projection"),
		environment: testcheck.Must(runrecord.NewEnvironment(runrecord.Environment{Host: "fixture", OS: "fixture", Arch: "fixture", Device: "fixture", Backend: "fixture", Driver: "fixture"}))(t),
	}
	_, _, judge.store = renderedDirectory(t, judge.identity.Model, judge.identity.Recipe)
	testcheck.Must(judge.store.Commit(t.Context(), artifact.Batch{Key: "fixture/calibration", Artifacts: []artifact.Descriptor{
		{ID: judge.identity.Model}, {ID: judge.identity.Definition}, {ID: judge.identity.Recipe}, {ID: judge.projection},
	}}))(t)
	return judge
}

// answer has the judge answer suite as itself over the media under root, and says how many questions it was put, each
// compared version's reading its record carries, and the metrics recorded.
func (judge calibrationJudge) answer(t *testing.T, root string, suite evaluation.GeneratedAnswerSuite) (int, map[string]evaluation.VersionReading, []runrecord.Metric) {
	t.Helper()
	ctx := t.Context()
	asked := 0
	runtime := blurBlindJudge{projectionRuntime{mediaFiles: &mediaFiles{root: root},
		identity: evaluation.MediaRuntime{Model: judge.identity.Model, Recipe: judge.identity.Recipe, Projection: judge.projection}}, &asked}
	campaign := keepJudgedAnswers(testcheck.Must(evaluation.NewIsolatedCampaign(judge.store, runtime, judge.identity, judge.environment, strings.Repeat("a", 40)))(t))
	compiled := testcheck.Must(campaign.CompileSuite(ctx, testcheck.Must(json.Marshal(suite))(t)))(t)
	result := testcheck.Must(campaign.Evaluate(ctx, compiled))(t)
	recorded := map[string]float64{}
	for _, metric := range testcheck.Must(runrecord.RequireEvaluation(ctx, judge.store, result.Evaluation))(t).Metrics {
		recorded[metric.Name] = metric.Value
	}
	readings := map[string]evaluation.VersionReading{}
	for _, reading := range evaluation.VersionReadings(recorded) {
		readings[reading.Version] = reading
	}
	t.Logf("%s: the judge's reading records %v", suite.Source, recorded)
	return asked, readings, result.Metrics
}

// readAs holds each version's reading to the outputs it reads lower, higher and the same, and to no other version.
func readAs(t *testing.T, source string, readings map[string]evaluation.VersionReading, want map[string][3]uint64) {
	t.Helper()
	for version, counts := range want {
		if got := readings[version]; [3]uint64{got.Lower, got.Higher, got.Same} != counts {
			t.Errorf("%s: the record reads %s %+v against the unchanged outputs, want %d lower, %d higher and %d the same", source, version, got, counts[0], counts[1], counts[2])
		}
	}
	if len(readings) != len(want) {
		t.Errorf("%s: the record reads the versions %v, want %d", source, readings, len(want))
	}
}

// checkerboard is a picture of squares of the size given, which a blur takes away.
func checkerboard(width, height, size int) image.Image {
	picture := image.NewNRGBA(image.Rect(0, 0, width, height))
	for y := range height {
		for x := range width {
			shade := uint8(0)
			if (x/size+y/size)%2 == 0 {
				shade = 255
			}
			picture.SetNRGBA(x, y, color.NRGBA{R: shade, G: shade, B: shade, A: 255})
		}
	}
	return picture
}

// TestAJudgeCalibrationIsAScorecardCell holds a judge's calibration to a measurement recorded with the judge's reading
// (measurements-are-not-tests): three small pictures a suite asks two questions of, each answered "A", are written again
// by the calibration's builder unchanged, blurred, noised and swapped for the next picture, and asked of a judge that
// answers "B" of a blurred picture as itself, as the judge's projection session asks it: once with the suite's own
// questions and once with the fidelity questions, which swap no picture. Each record carries each version's reading
// against the unchanged pictures: blurred lower at all three pictures, noised and swapped the same at every one. Built
// again into another folder and asked by the same judge, code and media, the suites put no question to the judge and
// record the same readings.
func TestAJudgeCalibrationIsAScorecardCell(t *testing.T) {
	t.Parallel()
	datasets := t.TempDir()
	testcheck.NoError(t, os.MkdirAll(filepath.Join(datasets, "outputs"), 0o755))
	source := evaluation.GeneratedAnswerSuite{Kind: evaluation.GeneratedAnswerKind, Schema: "fixture/calibration/v1", Source: "fixture/calibration",
		Judge: "judge.gguf", Transforms: []string{evaluation.TransformTrimSpace}}
	const pictures = 3
	for at := range pictures {
		name := fmt.Sprintf("picture-%d.png", at)
		testcheck.NoError(t, writePNG(filepath.Join(datasets, "outputs", name), checkerboard(32, 32, at+1)))
		for question := range 2 {
			source.Cases = append(source.Cases, evaluation.GeneratedAnswerCase{
				Name: fmt.Sprintf("fixture/%d/%d", at, question), MaxTokens: 1, Answers: []string{"A"}, Group: fmt.Sprintf("caption %d", at),
				Prompt: fmt.Sprintf("<overgo-media kind=image name=%s>\nAre the squares of size %d sharp, %d?\nA. yes\nB. no\nAnswer with the letter only.", name, at+1, question),
			})
		}
	}
	judge := newCalibrationJudge(t)
	calibrated := func() (int, [][]runrecord.Metric) {
		t.Helper()
		root := t.TempDir()
		suites := testcheck.Must(calibrationSuites(t.Context(), "", source, evaluation.JudgeCalibration{Suite: "suite.json", Media: "outputs", Outputs: pictures}, datasets, root))(t)
		if len(suites) != 2 {
			t.Fatalf("the calibration asks %d suites, want its own questions' and the fidelity questions'", len(suites))
		}
		total := 0
		var recorded [][]runrecord.Metric
		for at, suite := range suites {
			asked, readings, metrics := judge.answer(t, root, suite)
			total, recorded = total+asked, append(recorded, metrics)
			want := map[string][3]uint64{"blurred": {pictures, 0, 0}, "noised": {0, 0, pictures}, "swapped": {0, 0, pictures}}
			if at == 1 {
				delete(want, "swapped")
			}
			readAs(t, suite.Source, readings, want)
		}
		return total, recorded
	}
	// Four versions of each picture's two questions, and three, swapping none, of its two fidelity questions.
	asked, first := calibrated()
	if want := 4*pictures*2 + 3*pictures*len(fidelityQuestions); asked != want {
		t.Fatalf("the calibration put %d questions to the judge, want %d", asked, want)
	}
	if again, repeated := calibrated(); again != 0 || !slices.EqualFunc(repeated, first, slices.Equal) {
		t.Fatalf("built again and asked by the same judge, the calibration put %d questions and recorded %v, want none and %v", again, repeated, first)
	}
}

// TestAPairwiseCalibrationReadsEachVersionAgainstTheUnchanged holds the judge's pairwise calibration
// (pairwise-reading/sensitivity) to the same measurement: a render's three pictures are written again as a preset's
// renders of the same requests, unchanged, blurred, noised and swapped for the next request's, each set beside the
// render's own as a preset's pairwise reading is, and asked of a judge that answers by its side alone but chooses the
// render's own picture over a blurred one. Its record reads the blurred version chosen less often than the unchanged one
// at every request, and the noised and swapped ones as often.
func TestAPairwiseCalibrationReadsEachVersionAgainstTheUnchanged(t *testing.T) {
	t.Parallel()
	painter, painting := testutil.ArtifactID(t, artifact.KindModel, "painter"), testutil.ArtifactID(t, artifact.KindRecipe, "painting")
	reference := t.TempDir()
	const requests = 3
	manifest := renderManifest{Model: painter, Recipe: painting, Task: recipe.TaskImageGen, Draws: map[string]renderedMedia{}}
	for at := range requests {
		key := fmt.Sprintf("request-%d", at)
		testcheck.NoError(t, writePNG(filepath.Join(reference, key+".png"), checkerboard(16, 16, at+1)))
		manifest.Draws[key] = renderedMedia{File: key + ".png",
			Request: testcheck.Must(json.Marshal(map[string]any{"prompt": fmt.Sprintf("squares of size %d", at+1), "seed": at, "width": 16, "height": 16}))(t),
			Input:   testutil.ArtifactID(t, artifact.KindFile, key), Output: testutil.ArtifactID(t, artifact.KindOutput, key)}
	}
	testcheck.NoError(t, jsonfile.Write(filepath.Join(reference, renderManifestFile), manifest, renderFileMode))
	root := t.TempDir()
	suites := testcheck.Must(calibrationSuites(t.Context(), "", evaluation.GeneratedAnswerSuite{}, evaluation.JudgeCalibration{Media: filepath.Base(reference), Pairwise: true}, filepath.Dir(reference), root))(t)
	if len(suites) != 1 {
		t.Fatalf("the pairwise calibration asks %d suites, want one", len(suites))
	}
	asked, readings, _ := newCalibrationJudge(t).answer(t, root, suites[0])
	if want := 4 * requests * 2; asked != want {
		t.Fatalf("the pairwise calibration put %d questions to the judge, want each version's %d", asked, requests*2)
	}
	readAs(t, suites[0].Source, readings, map[string][3]uint64{"blurred": {requests, 0, 0}, "noised": {0, 0, requests}, "swapped": {0, 0, requests}})
}

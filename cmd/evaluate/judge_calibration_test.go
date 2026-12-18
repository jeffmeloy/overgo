package main

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"image"
	"image/color"
	"io/fs"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/evaluation"
	"overgo/internal/jsonfile"
	"overgo/internal/modelapi"
	"overgo/internal/modelrecipe"
	"overgo/internal/overgodb"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
	"overgo/internal/tokenizer"
)

// blurBlindJudge is a judge's model as its session opens it on the first question put to it (answeringModel), whose
// answering alone stands in for its model: it answers "A" of every picture of the files its runtime bound but a blurred
// one, and of a pair set side by side (evaluation.PairwiseMedium) the side a blurred version's picture is not on, sure
// of it, and counts the questions put to it.
type blurBlindJudge struct {
	files *mediaFiles
	asked *int
}

// ChoiceTokens names letter A token 0 and letter B token 1.
func (blurBlindJudge) ChoiceTokens(choices []string) ([]tokenizer.TokenID, error) {
	return []tokenizer.TokenID{0, 1}[:len(choices)], nil
}

func (j blurBlindJudge) Generate(_ context.Context, prompt string, options modelapi.GenerateOptions) ([]tokenizer.TokenID, string, error) {
	*j.asked++
	_, reference, _, _ := evaluation.ParseMediaPrompt(prompt)
	path := filepath.ToSlash(j.files.files[reference].path)
	answer, logits := "A", []float32{2, 0}
	if strings.Contains(path, "/blurred/") && !strings.HasSuffix(path, ".preset-B.png") {
		answer, logits = "B", []float32{0, 2}
	}
	if options.OnPromptEvaluated != nil {
		options.OnPromptEvaluated(modelapi.PromptEvaluation{Tokens: 1})
	}
	return make([]tokenizer.TokenID, 2), answer, options.OnToken(modelapi.TokenEvent{Piece: answer, Logits: logits})
}

// Close gives back nothing: the judge holds no card.
func (blurBlindJudge) Close() error { return nil }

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

// calibrationSession is one session of the judge over the media under a root, as openProjectionInto opens one: its
// model opens on the first question put to it (answeringModel), opened counting the opens and asked the questions.
type calibrationSession struct {
	campaign      *evaluation.Campaign
	store         *overgodb.Store
	opened, asked int
}

// session opens a session of the judge over the media under root, its model not yet opened.
func (judge calibrationJudge) session(t *testing.T, root string) *calibrationSession {
	t.Helper()
	session := &calibrationSession{store: judge.store}
	files := &mediaFiles{root: root}
	runtime := projectionRuntime{mediaFiles: files, identity: evaluation.MediaRuntime{Model: judge.identity.Model, Recipe: judge.identity.Recipe, Projection: judge.projection},
		projected: &answeringModel{open: func() (answering, error) {
			session.opened++
			return blurBlindJudge{files: files, asked: &session.asked}, nil
		}}}
	session.campaign = keepJudgedAnswers(testcheck.Must(evaluation.NewIsolatedCampaign(judge.store, runtime, judge.identity, judge.environment, strings.Repeat("a", 40)))(t))
	return session
}

// answer has the judge answer suite as itself, and says each compared version's reading its record carries and the
// metrics recorded.
func (session *calibrationSession) answer(t *testing.T, suite evaluation.GeneratedAnswerSuite) (map[string]evaluation.VersionReading, []runrecord.Metric) {
	t.Helper()
	ctx := t.Context()
	compiled := testcheck.Must(session.campaign.CompileSuite(ctx, testcheck.Must(json.Marshal(suite))(t)))(t)
	result := testcheck.Must(session.campaign.Evaluate(ctx, compiled))(t)
	recorded := map[string]float64{}
	for _, metric := range testcheck.Must(runrecord.RequireEvaluation(ctx, session.store, result.Evaluation))(t).Metrics {
		recorded[metric.Name] = metric.Value
	}
	readings := map[string]evaluation.VersionReading{}
	for _, reading := range evaluation.VersionReadings(recorded) {
		readings[reading.Version] = reading
	}
	t.Logf("%s: the judge's reading records %v", suite.Source, recorded)
	return readings, result.Metrics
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
	datasets, source := calibrationFixture(t)
	judge := newCalibrationJudge(t)
	calibrated := func() (int, [][]runrecord.Metric) {
		t.Helper()
		root := t.TempDir()
		suites := testcheck.Must(calibrationSuites(t.Context(), "", source, evaluation.JudgeCalibration{Suite: "suite.json", Media: "outputs", Outputs: fixturePictures}, datasets, root))(t)
		if len(suites) != 2 {
			t.Fatalf("the calibration asks %d suites, want its own questions' and the fidelity questions'", len(suites))
		}
		session := judge.session(t, root)
		var recorded [][]runrecord.Metric
		for at, suite := range suites {
			readings, metrics := session.answer(t, suite)
			recorded = append(recorded, metrics)
			want := map[string][3]uint64{"blurred": {fixturePictures, 0, 0}, "noised": {0, 0, fixturePictures}, "swapped": {0, 0, fixturePictures}}
			if at == 1 {
				delete(want, "swapped")
			}
			readAs(t, suite.Source, readings, want)
		}
		return session.asked, recorded
	}
	// Four versions of each picture's two questions, and three, swapping none, of its two fidelity questions.
	asked, first := calibrated()
	if want := 4*fixturePictures*2 + 3*fixturePictures*len(fidelityQuestions); asked != want {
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
// at every request, and the noised and swapped ones as often. The render is a frozen one, drawn before draws named the
// environment they ran in (SQA-844), as every calibration render the data root holds is: each version is composed from
// the render's own draws, comparing no two renders (evaluation.MatchArms), so the calibration builds and writes no
// render of its own; the same render with its environments named builds the same suite.
func TestAPairwiseCalibrationReadsEachVersionAgainstTheUnchanged(t *testing.T) {
	t.Parallel()
	painter, painting := testutil.ArtifactID(t, artifact.KindModel, "painter"), testutil.ArtifactID(t, artifact.KindRecipe, "painting")
	const requests = 3
	// render writes the render's pictures and its manifest, each draw naming environment, none where it is zero.
	render := func(environment artifact.ID) string {
		t.Helper()
		reference := filepath.Join(t.TempDir(), "render")
		testcheck.NoError(t, os.MkdirAll(reference, 0o755))
		manifest := renderManifest{Model: painter, Recipe: painting, Task: recipe.TaskImageGen, Draws: map[string]renderedMedia{}}
		for at := range requests {
			key := fmt.Sprintf("request-%d", at)
			testcheck.NoError(t, writePNG(filepath.Join(reference, key+".png"), checkerboard(16, 16, at+1)))
			manifest.Draws[key] = renderedMedia{File: key + ".png",
				Request: testcheck.Must(json.Marshal(map[string]any{"prompt": fmt.Sprintf("squares of size %d", at+1), "seed": at, "width": 16, "height": 16}))(t),
				Input:   testutil.ArtifactID(t, artifact.KindFile, key), Output: testutil.ArtifactID(t, artifact.KindOutput, key), Environment: environment}
		}
		testcheck.NoError(t, jsonfile.Write(filepath.Join(reference, renderManifestFile), manifest, renderFileMode))
		return reference
	}
	legacy := render(artifact.ID{})
	if written := testcheck.Must(os.ReadFile(filepath.Join(legacy, renderManifestFile)))(t); bytes.Contains(written, []byte(`"environment"`)) {
		t.Fatalf("the legacy render's manifest names an environment: %s", written)
	}
	root := t.TempDir()
	built := func(reference, root string) evaluation.GeneratedAnswerSuite {
		t.Helper()
		suites, err := calibrationSuites(t.Context(), "", evaluation.GeneratedAnswerSuite{}, evaluation.JudgeCalibration{Media: filepath.Base(reference), Pairwise: true}, filepath.Dir(reference), root)
		if err != nil {
			t.Fatalf("the pairwise calibration of a render drawn before draws named their environment was refused: %v", err)
		}
		if len(suites) != 1 {
			t.Fatalf("the pairwise calibration asks %d suites, want one", len(suites))
		}
		return suites[0]
	}
	suite := built(legacy, root)
	testcheck.NoError(t, filepath.WalkDir(root, func(path string, entry fs.DirEntry, err error) error {
		if err == nil && (entry.Name() == renderManifestFile || entry.Name() == "pairwise.json") {
			err = fmt.Errorf("the calibration wrote %s, a render or reading of its own, where it composes each version from the render's draws", path)
		}
		return err
	}))
	if named := built(render(testutil.ArtifactID(t, artifact.KindEvidence, "environment")), t.TempDir()); !reflect.DeepEqual(named, suite) {
		t.Fatalf("the render with its environments named built %+v, without them %+v; want one suite", named, suite)
	}
	session := newCalibrationJudge(t).session(t, root)
	readings, _ := session.answer(t, suite)
	if want := 4 * requests * 2; session.asked != want {
		t.Fatalf("the pairwise calibration put %d questions to the judge, want each version's %d", session.asked, requests*2)
	}
	readAs(t, suite.Source, readings, map[string][3]uint64{"blurred": {requests, 0, 0}, "noised": {0, 0, requests}, "swapped": {0, 0, requests}})
}

// fixturePictures is how many pictures calibrationFixture's suite asks about.
const fixturePictures = 3

// calibrationFixture is a datasets root holding fixturePictures small pictures under outputs, and the suite that asks
// two questions of each, each answered "A", naming a judge.
func calibrationFixture(t *testing.T) (string, evaluation.GeneratedAnswerSuite) {
	t.Helper()
	datasets := t.TempDir()
	testcheck.NoError(t, os.MkdirAll(filepath.Join(datasets, "outputs"), 0o755))
	source := evaluation.GeneratedAnswerSuite{Kind: evaluation.GeneratedAnswerKind, Schema: "fixture/calibration/v1", Source: "fixture/calibration",
		Judge: "judge.gguf", Transforms: []string{evaluation.TransformTrimSpace}}
	for at := range fixturePictures {
		name := fmt.Sprintf("picture-%d.png", at)
		testcheck.NoError(t, writePNG(filepath.Join(datasets, "outputs", name), checkerboard(32, 32, at+1)))
		for question := range 2 {
			source.Cases = append(source.Cases, evaluation.GeneratedAnswerCase{
				Name: fmt.Sprintf("fixture/%d/%d", at, question), MaxTokens: 1, Answers: []string{"A"}, Group: fmt.Sprintf("caption %d", at),
				Prompt: fmt.Sprintf("<overgo-media kind=image name=%s>\nAre the squares of size %d sharp, %d?\nA. yes\nB. no\nAnswer with the letter only.", name, at+1, question),
			})
		}
	}
	return datasets, source
}

// TestAnUnchangedCalibrationLoadsNoJudge holds a judge's session to opening its model on the first question no kept
// answer covers (lazy-judge): a calibration answered once and built again unchanged, asked of a new session of the same
// judge, code and media, replays every answer and opens no judge, where -build-judge-calibration had loaded a 27B
// judge's weights and projector each cycle to ask nothing; with one question changed, the session opens the judge
// once and asks it that question alone.
func TestAnUnchangedCalibrationLoadsNoJudge(t *testing.T) {
	t.Parallel()
	datasets, source := calibrationFixture(t)
	judge := newCalibrationJudge(t)
	calibration := evaluation.JudgeCalibration{Suite: "suite.json", Media: "outputs", Outputs: fixturePictures}
	calibrated := func(source evaluation.GeneratedAnswerSuite) *calibrationSession {
		t.Helper()
		root := t.TempDir()
		session := judge.session(t, root)
		for _, suite := range testcheck.Must(calibrationSuites(t.Context(), "", source, calibration, datasets, root))(t) {
			session.answer(t, suite)
		}
		return session
	}
	if first := calibrated(source); first.opened != 1 || first.asked == 0 {
		t.Fatalf("the first calibration opened the judge %d times and asked it %d questions, want once and every question", first.opened, first.asked)
	}
	if again := calibrated(source); again.opened != 0 || again.asked != 0 {
		t.Fatalf("an unchanged calibration opened the judge %d times and asked it %d questions, want none", again.opened, again.asked)
	}
	changed := source
	changed.Cases = slices.Clone(source.Cases)
	changed.Cases[0].Prompt = strings.Replace(changed.Cases[0].Prompt, "sharp", "crisp", 1)
	// The changed question is asked of each version of its picture: unchanged, blurred, noised and swapped in.
	if after := calibrated(changed); after.opened != 1 || after.asked != 4 {
		t.Fatalf("with one question changed the calibration opened the judge %d times and asked it %d questions, want once and its 4 versions", after.opened, after.asked)
	}
}

// TestASecondJudgeIsCalibratedOnTheSuitesAnotherJudgeNames holds which suites a judge is calibrated on: every suite a
// judge is calibrated on that the datasets root holds, the judge it names or not, so a second judge's readings of the
// same versions of the same outputs stand on its own row beside the first's (measurements-are-not-tests/rest: a
// second judge's agreement is its calibration, not a test's level); a root that holds none is refused.
func TestASecondJudgeIsCalibratedOnTheSuitesAnotherJudgeNames(t *testing.T) {
	// Serial: name the cell's read log.
	base := t.TempDir()
	datasets := dataroot.ForBase(base).Datasets
	notes := filepath.Join(base, "reads")
	testcheck.NoError(t, dataroot.StartReadNotes(notes, base))
	t.Setenv(dataroot.Env, base)
	t.Setenv(dataroot.ReadsEnvironment, notes)
	calibration := evaluation.JudgeCalibrations[0]
	testcheck.NoError(t, os.MkdirAll(filepath.Dir(filepath.Join(datasets, calibration.Suite)), 0o755))
	testcheck.NoError(t, jsonfile.Write(filepath.Join(datasets, calibration.Suite), evaluation.GeneratedAnswerSuite{Kind: evaluation.GeneratedAnswerKind,
		Schema: "fixture/calibration/v1", Source: "fixture/calibration", Judge: "first.gguf"}, renderFileMode))
	sources, calibrations, err := heldCalibrations(datasets)
	testcheck.NoError(t, err)
	if len(sources) != 1 || sources[0].Judge != "first.gguf" || calibrations[0] != calibration {
		t.Fatalf("the root's calibrations read %+v for %+v, want the one suite, naming the first judge, for any judge", sources, calibrations)
	}
	var want []string
	for _, spec := range evaluation.JudgeCalibrations {
		want = append(want, "datasets/"+spec.Suite)
	}
	if got := testcheck.Must(dataroot.ReadNotes(notes, base))(t); !slices.Equal(got, want) {
		t.Fatalf("calibration read %q, want every suite including absent ones %q", got, want)
	}
	if _, _, err := heldCalibrations(t.TempDir()); err == nil {
		t.Fatal("a root that holds no calibration suite was taken as one")
	}
}

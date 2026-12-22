package main

import (
	"bytes"
	"encoding/json"
	"errors"
	"image"
	"image/png"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/capabilityruntime"
	"overgo/internal/dataroot"
	"overgo/internal/evaluation"
	"overgo/internal/jsonfile"
	"overgo/internal/modelapi"
	"overgo/internal/overgodb"
	"overgo/internal/overgodbtest"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
	"overgo/internal/scorecard"
	"overgo/internal/scorecard/metric"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// renderedDirectory writes a picture named by its digest and the manifest that
// binds the directory to a model and recipe.
func renderedDirectory(t *testing.T, model, recipeID artifact.ID) (directory, key string, store *overgodb.Store) {
	t.Helper()
	directory = t.TempDir()
	var err error
	store = testcheck.Must(overgodb.Open(t.TempDir()))(t)
	t.Cleanup(func() {
		if err := store.Close(); err != nil {
			t.Error(err)
		}
	})
	picture := []byte("a picture the model drew")
	output := testcheck.Must(artifact.IdentifyBytes(artifact.KindOutput, picture))(t)
	request, key, err := renderRequest(map[string]any{"seed": float64(1)}, nil, renderPrompt{ID: "coco_1", Prompt: "a cat"}, 0)
	testcheck.NoError(t, err)
	inputContent := testcheck.Must(capabilityruntime.InputContent("overgo.image-gen-input.v1", json.RawMessage(request)))(t)
	input := inputContent.Descriptor.ID
	commit := strings.Repeat("a", 40)
	run := testcheck.Must(runrecord.NewBoundRun(recipeID, runrecord.OutcomeSucceeded, []artifact.ID{input}, []artifact.ID{output}, "", commit, testutil.ArtifactID(t, artifact.KindEvidence, "environment"), 1, nil))(t)
	content := testcheck.Must(run.Content())(t)
	if _, err := artifact.Publish(t.Context(), store, artifact.Batch{Key: "render-fixture", Contents: []artifact.Content{content, inputContent}}); err != nil {
		t.Fatal(err)
	}
	name := output.DigestHex() + ".png"
	testcheck.NoError(t, os.WriteFile(filepath.Join(directory, name), picture, 0o600))
	manifest := renderManifest{Model: model, Recipe: recipeID, Task: recipe.TaskImageGen, CodeCommit: commit, Draws: map[string]renderedMedia{
		key: {File: name, Request: request, Input: input, Output: output, Run: run.ID},
	}}
	testcheck.NoError(t, jsonfile.Write(filepath.Join(directory, renderManifestFile), manifest, 0o600))
	return directory, key, store
}

// TestAPictureIsJudgedOnlyWhenTheEvaluatedRecipeDrewIt holds the render
// manifest to what binds a picture to the model being scored: the model and
// recipe it names, a picture it lists, and bytes that are the digest the file
// is named for.
func TestAPictureIsJudgedOnlyWhenTheEvaluatedRecipeDrewIt(t *testing.T) {
	t.Parallel()
	model := testutil.ArtifactID(t, artifact.KindModel, "drawing-model")
	recipeID := testutil.ArtifactID(t, artifact.KindRecipe, "drawing-recipe")
	directory, name, store := renderedDirectory(t, model, recipeID)
	held := testcheck.Must(verifyRendered(t.Context(), store, directory, model, recipeID, name))(t)
	var manifest renderManifest
	testcheck.NoError(t, jsonfile.Decode(filepath.Join(directory, renderManifestFile), &manifest))
	for label, change := range map[string]func(*renderedMedia){
		"missing producer":     func(v *renderedMedia) { v.Run = artifact.ID{} },
		"unrecorded producer":  func(v *renderedMedia) { v.Run = testutil.ArtifactID(t, artifact.KindRun, "other") },
		"changed request":      func(v *renderedMedia) { v.Request = json.RawMessage(`{"prompt":"another"}`) },
		"wrong producer input": func(v *renderedMedia) { v.Input = testutil.ArtifactID(t, artifact.KindFile, "other") },
	} {
		changed := held
		change(&changed)
		manifest.Draws[name] = changed
		testcheck.NoError(t, jsonfile.Write(filepath.Join(directory, renderManifestFile), manifest, 0o600))
		if _, err := verifyRendered(t.Context(), store, directory, model, recipeID, name); err == nil {
			t.Errorf("%s was qualified", label)
		}
	}
	for label, raw := range map[string]json.RawMessage{
		"changed prompt": json.RawMessage(`{"prompt":"not what the producer consumed","seed":1}`),
		"missing prompt": json.RawMessage(`{"seed":1}`),
	} {
		forged := held
		forged.Request = raw
		forgedKey := testcheck.Must(artifact.JSONID(artifact.KindFile, forged.Request))(t)
		manifest.Draws = map[string]renderedMedia{forgedKey.DigestHex(): forged}
		testcheck.NoError(t, jsonfile.Write(filepath.Join(directory, renderManifestFile), manifest, 0o600))
		if _, err := verifyRendered(t.Context(), store, directory, model, recipeID, forgedKey.DigestHex()); err == nil {
			t.Errorf("%s borrowed another producer", label)
		}
	}
	zero := held
	var zeroFields map[string]any
	testcheck.NoError(t, json.Unmarshal(held.Request, &zeroFields))
	zeroFields["steps"] = 0
	zero.Request = testcheck.Must(json.Marshal(zeroFields))(t)
	zeroKey := testcheck.Must(artifact.JSONID(artifact.KindFile, zero.Request))(t)
	manifest.Draws = map[string]renderedMedia{zeroKey.DigestHex(): zero}
	testcheck.NoError(t, jsonfile.Write(filepath.Join(directory, renderManifestFile), manifest, 0o600))
	if _, err := verifyRendered(t.Context(), store, directory, model, recipeID, zeroKey.DigestHex()); err != nil {
		t.Fatalf("omitted numeric zero changed request semantics: %v", err)
	}
	// A capability run records no commit, as the workflow runtime publishes it, and
	// stays bound by its recipe, request and output; one that records another
	// commit than the manifest's does not qualify.
	bare := testcheck.Must(runrecord.NewRun(recipeID, runrecord.OutcomeSucceeded, []artifact.ID{held.Input}, []artifact.ID{held.Output}, ""))(t)
	bareContent := testcheck.Must(bare.Content())(t)
	if _, err := artifact.Publish(t.Context(), store, artifact.Batch{Key: "render-fixture/bare", Contents: []artifact.Content{bareContent}}); err != nil {
		t.Fatal(err)
	}
	unstamped := held
	unstamped.Run = bare.ID
	manifest.Draws = map[string]renderedMedia{name: unstamped}
	testcheck.NoError(t, jsonfile.Write(filepath.Join(directory, renderManifestFile), manifest, 0o600))
	if _, err := verifyRendered(t.Context(), store, directory, model, recipeID, name); err != nil {
		t.Fatalf("a run that records no commit was refused: %v", err)
	}
	drawnAt := manifest.CodeCommit
	manifest.CodeCommit, manifest.Draws = strings.Repeat("b", len(drawnAt)), map[string]renderedMedia{name: held}
	testcheck.NoError(t, jsonfile.Write(filepath.Join(directory, renderManifestFile), manifest, 0o600))
	if _, err := verifyRendered(t.Context(), store, directory, model, recipeID, name); err == nil {
		t.Error("a run of another commit was judged")
	}
	manifest.CodeCommit, manifest.Draws = drawnAt, nil
	testcheck.NoError(t, jsonfile.Write(filepath.Join(directory, renderManifestFile), manifest, 0o600))
	if _, err := verifyRendered(t.Context(), store, directory, model, recipeID, name); err == nil {
		t.Error("legacy provenance was qualified")
	}
	manifest.Draws = map[string]renderedMedia{name: held}
	testcheck.NoError(t, jsonfile.Write(filepath.Join(directory, renderManifestFile), manifest, 0o600))
	if _, err := verifyRendered(t.Context(), store, directory, testutil.ArtifactID(t, artifact.KindModel, "another-model"), recipeID, name); err == nil {
		t.Error("a picture another model drew was judged as this one's")
	}
	if _, err := verifyRendered(t.Context(), store, directory, model, testutil.ArtifactID(t, artifact.KindRecipe, "another-recipe"), name); err == nil {
		t.Error("a picture another recipe drew was judged as this one's")
	}
	if _, err := verifyRendered(t.Context(), store, directory, model, recipeID, "unlisted.png"); err == nil {
		t.Error("a picture the manifest does not list was judged")
	}
	testcheck.NoError(t, os.WriteFile(filepath.Join(directory, held.File), []byte("another picture"), 0o600))
	if _, err := verifyRendered(t.Context(), store, directory, model, recipeID, name); err == nil {
		t.Error("bytes that are not the digest the file is named for were judged")
	}
	if _, err := verifyRendered(t.Context(), store, t.TempDir(), model, recipeID, name); err == nil {
		t.Error("a directory with no render manifest was judged")
	}
}

// TestARenderReusesOnlyWhatTheSameRecipeAndSettingsDrew holds what a render may take
// from a directory already drawn into: the files of the captions its manifest lists,
// when the model, recipe, task and settings are the render's own, with the commit that
// drew them kept; nothing from a directory with no manifest; and a refusal for media
// another recipe or other settings drew.
func TestARenderReusesOnlyWhatTheSameRecipeAndSettingsDrew(t *testing.T) {
	t.Parallel()
	model := testutil.ArtifactID(t, artifact.KindModel, "drawing-model")
	recipeID := testutil.ArtifactID(t, artifact.KindRecipe, "drawing-recipe")
	want := renderManifest{Model: model, Recipe: recipeID, Task: recipe.TaskImageGen, CodeCommit: "new", Draws: map[string]renderedMedia{}}
	fresh, err := alreadyDrawn(t.TempDir(), want)
	if err != nil || len(fresh.Draws) != 0 || fresh.CodeCommit != "new" {
		t.Fatalf("an empty directory gave %+v, %v; want nothing to reuse and this render's commit", fresh, err)
	}
	directory, name, store := renderedDirectory(t, model, recipeID)
	if _, err := verifyRendered(t.Context(), store, directory, model, recipeID, name); err != nil {
		t.Fatal(err)
	}
	held, err := alreadyDrawn(directory, want)
	if err != nil || len(held.Draws) != 1 || held.CodeCommit != strings.Repeat("a", 40) {
		t.Fatalf("a directory this recipe drew gave %+v, %v; want its picture and the commit that drew it", held, err)
	}
	other := want
	other.Recipe = testutil.ArtifactID(t, artifact.KindRecipe, "another-recipe")
	if _, err := alreadyDrawn(directory, other); err == nil {
		t.Error("media another recipe drew were reused")
	}
	resized := want
	resized.Settings = map[string]float64{"width": 416}
	if _, err := alreadyDrawn(directory, resized); err == nil {
		t.Error("media drawn with other settings were reused")
	}
	for _, item := range []struct {
		label    string
		prompt   renderPrompt
		settings map[string]float64
		index    int
		same     bool
	}{
		{"same", renderPrompt{ID: "coco_1", Prompt: "a cat"}, nil, 0, true},
		{"case renamed", renderPrompt{ID: "other", Prompt: "a cat"}, nil, 0, true},
		{"prompt", renderPrompt{ID: "coco_1", Prompt: "a dog"}, nil, 0, false},
		{"source", renderPrompt{Prompt: "a cat", Source: testutil.ArtifactID(t, artifact.KindFile, "source")}, nil, 0, false},
		{"seed index", renderPrompt{Prompt: "a cat"}, nil, 1, false},
		{"seed setting", renderPrompt{Prompt: "a cat"}, map[string]float64{"seed": 2}, 0, false},
		{"size", renderPrompt{Prompt: "a cat"}, map[string]float64{"width": 416}, 0, false},
	} {
		_, request, err := renderRequest(map[string]any{"seed": float64(1)}, item.settings, item.prompt, item.index)
		testcheck.NoError(t, err)
		_, hit := held.Draws[request]
		if hit != item.same {
			t.Errorf("%s reuse=%v want %v", item.label, hit, item.same)
		}
	}
}

// TestAJudgedRuntimeAnswersOnlyAboutAVerifiedPicture holds the judge to its
// contract: it names itself, it asks nothing of a prompt that names no picture,
// and it looks at nothing the manifest does not bind to the evaluated recipe.
func TestAJudgedRuntimeAnswersOnlyAboutAVerifiedPicture(t *testing.T) {
	t.Parallel()
	model := testutil.ArtifactID(t, artifact.KindModel, "drawing-model")
	recipeID := testutil.ArtifactID(t, artifact.KindRecipe, "drawing-recipe")
	directory, name, store := renderedDirectory(t, model, recipeID)
	judge := judgedRuntime{projectionRuntime: projectionRuntime{mediaFiles: &mediaFiles{root: directory}, identity: evaluation.MediaRuntime{Model: model, Recipe: recipeID}}, model: model, recipe: recipeID, store: store}
	want, _ := artifact.JSONID(artifact.KindProfile, judge.identity)
	if judge.Judge() != want.String() {
		t.Fatalf("the judge names itself %q", judge.Judge())
	}
	input := testcheck.Must(judge.ResolveMedia(t.Context(), evaluation.MediaImage, name))(t)
	if !input.Producer.Valid() || !input.Request.Valid() {
		t.Fatal("producing request was lost")
	}
	other := judge
	other.identity.Recipe = testutil.ArtifactID(t, artifact.KindRecipe, "changed-judge")
	if other.Judge() == judge.Judge() {
		t.Fatal("changed admitted judge recipe kept its identity")
	}
	reference := testcheck.Must(input.Reference())(t)
	if _, err := judge.mediaFiles.read(reference); err != nil {
		t.Fatal(err)
	}
	bound := judge.files[reference]
	fixed := &mediaFiles{}
	original := testcheck.Must(fixed.bind(bound.path, evaluation.MediaInput{Runtime: judge.identity, Decode: evaluation.MediaDecode{Format: "image"}}))(t)
	copyPath := filepath.Join(t.TempDir(), "relocated.png")
	raw := testcheck.Must(os.ReadFile(bound.path))(t)
	testcheck.NoError(t, os.WriteFile(copyPath, raw, 0o600))
	relocated, err := fixed.bind(copyPath, evaluation.MediaInput{Runtime: judge.identity, Decode: evaluation.MediaDecode{Format: "image"}})
	if err != nil || relocated != original {
		t.Fatalf("identical content relocation changed binding: %v", err)
	}
	testcheck.NoError(t, os.WriteFile(bound.path, []byte("changed after binding"), 0o600))
	if _, err := judge.mediaFiles.read(reference); err == nil {
		t.Fatal("changed bytes reached the judge")
	}
	changed, err := fixed.bind(bound.path, evaluation.MediaInput{Runtime: judge.identity, Decode: evaluation.MediaDecode{Format: "image"}})
	if err != nil || changed.Content == original.Content {
		t.Fatalf("changed fixed bytes kept binding: %v", err)
	}
	if _, _, err := judge.Generate(t.Context(), "Which?", modelapi.GenerateOptions{}); err == nil {
		t.Error("a prompt that names no picture was answered")
	}
	drawn, undrawn := "<overgo-media kind=image name="+reference+">", "<overgo-media kind=image name=undrawn>"
	if _, _, err := judge.Generate(t.Context(), strings.Join([]string{drawn, undrawn, "Which?"}, "\n"), modelapi.GenerateOptions{}); err == nil || !strings.Contains(err.Error(), "provenance") {
		t.Errorf("a second picture no manifest binds was shown to the judge: %v", err)
	}
	foreign := judge
	foreign.recipe = testutil.ArtifactID(t, artifact.KindRecipe, "another-recipe")
	if _, err := foreign.ResolveMedia(t.Context(), evaluation.MediaImage, name); err == nil {
		t.Error("a picture another recipe drew was answered about")
	}
}

// A lost source must leave the design visible, never turn the requested
// count into available families or start a draw. Quadrupling independent
// families halves the detectable difference.
func TestAuditPowerMDEAndSupplyInventory(t *testing.T) {
	roots, _ := overgodbtest.DataRoot(t)
	t.Setenv(dataroot.Env, filepath.Dir(roots.Store))
	args := []string{"-heldout-tifa", "klein-power", "-render-tifa", filepath.Join(t.TempDir(), "missing.json")}
	for cases, want := range map[string]string{"64": "53.02 pp", "256": "26.51 pp"} {
		err := runEvaluationCommand(append(args, "-cases", cases)...)
		if !errors.Is(err, os.ErrNotExist) || !strings.Contains(err.Error(), "supply unknown") || !strings.Contains(err.Error(), want) {
			t.Fatalf("missing source for %s families: want unknown supply and %s, got %v", cases, want, err)
		}
	}
	for _, extra := range [][]string{{"-cases", "0"}, {"-seed", "1"}, {"-model-path", "native"}, {"-weight-panel", "pack"}} {
		if err := runEvaluationCommand(append(args, extra...)...); err == nil || !strings.Contains(err.Error(), "usage:") {
			t.Fatalf("invalid power request %v reached source or generator: %v", extra, err)
		}
	}

	// A missing sealed manifest must not hide the measured cells or give
	// the proposed sample any supply. Five trials require unanimity, so
	// at 80% power the alternative win probability is the fifth root of .8.
	row := scorecard.Row{Name: "generator", Task: recipe.TaskImageGen, Cells: map[metric.Name]scorecard.Cell{}}
	for _, column := range metric.Columns {
		row.Cells[column] = scorecard.Cell{Reason: "unmeasured"}
	}
	source := testutil.ArtifactID(t, artifact.KindEvidence, "reference")
	row.Cells[metric.Load] = scorecard.Cell{Source: source, Unit: "ms", Repeats: []float64{11, 11, 11, 11, 14}}
	row.Cells[metric.PeakMemory] = scorecard.Cell{Source: source, Unit: "bytes", Repeats: []float64{10, 10, 10, 10}}
	row.Heldout = []scorecard.Cell{{Source: source, Cases: 5, Version: &evaluation.VersionReading{Lower: 3, Higher: 1, Same: 1}}}
	testcheck.Must(scorecard.Publish(scorecard.Directory(roots.Store), time.Now(), scorecard.Record{Rows: []scorecard.Row{row}}))(t)
	out := testcheck.Must(os.CreateTemp(t.TempDir(), "audit"))(t)
	stdout := os.Stdout
	os.Stdout = out
	err := runEvaluationCommand("-audit-power")
	os.Stdout = stdout
	testcheck.NoError(t, out.Close())
	if err == nil || !strings.Contains(err.Error(), "supply unknown") {
		t.Fatalf("missing manifest gave %v", err)
	}
	var report struct {
		Registry string
		Cells    []struct {
			Column metric.Name
			Wins   int      `json:"required_wins"`
			MDE    float64  `json:"mde_win_probability_above_half"`
			Shift  *float64 `json:"empirical_shift_must_exceed"`
			Reason string
		}
	}
	testcheck.NoError(t, json.Unmarshal(testcheck.Must(os.ReadFile(out.Name()))(t), &report))
	if report.Registry == "" || len(report.Cells) != 3 {
		t.Fatalf("lost registry or cells: %+v", report)
	}
	for _, cell := range report.Cells {
		if cell.Column == metric.PeakMemory {
			if cell.Reason == "" || cell.Wins != 0 || cell.Shift != nil {
				t.Fatal("four pairs gave a decision", cell)
			}
			continue
		}
		if cell.Wins != 5 || math.Abs(cell.MDE-(math.Pow(0.8, 0.2)-0.5)) > testcheck.MixedRoundingBound(0, 2*cell.Wins+1, 1) {
			t.Fatal("wrong five-pair power", cell)
		}
		if cell.Column == metric.Load && (cell.Shift == nil || *cell.Shift != 3) {
			t.Fatal("lost empirical noise", cell)
		}
	}
	proposal := []string{"-audit-power", "-audit-task", "image-gen", "-cases", "5", "-audit-effect", "0.5"}
	if err := runEvaluationCommand(proposal...); err == nil || !strings.Contains(err.Error(), "unspent") {
		t.Fatalf("spent unknown supply: %v", err)
	}
	if err := runEvaluationCommand(append(proposal, "-model-path", "native")...); err == nil || !strings.Contains(err.Error(), "usage:") {
		t.Fatalf("mixed audit and device work: %v", err)
	}
}

// TestHeldoutTIFARequiresAnIsolatedSelection rejects a mixed operation
// before opening a source file or the generator.
func TestHeldoutTIFARequiresAnIsolatedSelection(t *testing.T) {
	for _, args := range [][]string{
		{"-heldout-tifa", "selection", "-render-tifa", "file", "-reference-render", "kept", "-judge", "judge", "-suite-out", "out", "-model-path", "model"},
		{"-heldout-tifa", "prepare"},
		{"-weight-panel", "pack", "-render-tifa", "file"},
		{"-heldout-tifa", "prepare", "-render-tifa", "file", "-weight-panel", "pack"},
		{"-heldout-tifa", "selection", "-render-tifa", "file", "-weight-panel", "pack", "-model-path", "model"},
		{"-heldout-tifa=", "-render-tifa", "file"},
		{"-heldout-tifa", "prepare", "-render-tifa", "file", "-model-path", "model"},
		{"-heldout-tifa", "prepare", "-render-tifa", "file", "-render-vidgen", "clips"},
		{"-heldout-tifa", "selection", "-render-tifa", "file", "-cases", "2", "-seed", "1"},
		{"-heldout-tifa", "selection", "-render-tifa", "file", "-model-path", "model", "-media-out", "images", "-suite-out", "suite", "-judge", "judge", "-render-preset", "alternate"},
	} {
		if err := runEvaluationCommand(args...); err == nil || !strings.Contains(err.Error(), "-heldout-tifa prepare") {
			t.Fatalf("unexpected outcome for %v: %v", args, err)
		}
	}
}

// TestHeldoutQuestionsReuseTheExactDraw checks that a changed prompt or file
// cannot silently substitute another image in a rejudgment.
func TestHeldoutQuestionsReuseTheExactDraw(t *testing.T) {
	t.Parallel()
	directory, key, store := renderedDirectory(t, testutil.ArtifactID(t, artifact.KindModel, "generator"), testutil.ArtifactID(t, artifact.KindRecipe, "recipe"))
	ask := func(caption string) (evaluation.GeneratedAnswerSuite, error) {
		return referenceTIFA(t.Context(), store, []evaluation.TIFAItem{{ID: "coco_1", Caption: caption, Questions: []evaluation.TIFAQuestion{
			{Question: "a cat?", Choices: []string{"yes", "no"}, Answer: "yes"},
		}}}, directory, "judge")
	}
	suite := testcheck.Must(ask("a cat"))(t)
	if len(suite.Cases) != 1 || suite.Judge != "judge" || suite.Source != "tifa-v1.0/permuted-questions" {
		t.Fatalf("unexpected suite %+v", suite)
	}
	if _, image, _, _ := evaluation.ParseMediaPrompt(suite.Cases[0].Prompt); image != key {
		t.Fatalf("asked about %s, want retained picture %s", image, key)
	}
	if _, err := ask("a dog"); err == nil {
		t.Fatal("the cat was reused for a different caption")
	}
	drawn := testcheck.Must(readRender(directory))(t)
	testcheck.NoError(t, os.WriteFile(filepath.Join(directory, drawn.Draws[key].File), []byte("different"), 0o600))
	if _, err := ask("a cat"); err == nil {
		t.Fatal("the same question was asked of a replacement picture")
	}
}

// TestReplayRejectsStaleRuntimeBase exercises the command with a complete
// saved draw. Changing only the producer must lose live credit.
func TestReplayRejectsStaleRuntimeBase(t *testing.T) {
	dir := t.TempDir()
	data := []byte("tap")
	var pixels bytes.Buffer
	testcheck.NoError(t, png.Encode(&pixels, image.NewRGBA(image.Rect(0, 0, 16, 16))))
	receipt := flowReceipt{Base: runrecord.RunningCommit(), Files: map[string]artifact.ID{}}
	pin := flowRecipes["klein"]
	receipt.Request.Prompt, receipt.Request.Width, receipt.Request.Height, receipt.Request.Steps = "cup", 16, 16, pin.steps
	receipt.Request.Seed = 42
	receipt.Model = testcheck.Must(artifact.ParseID("model:sha256:" + pin.model))(t)
	receipt.Recipe = testcheck.Must(artifact.ParseID("recipe:sha256:" + pin.standard.recipe))(t)
	receipt.Profile = testcheck.Must(artifact.ParseID("file:sha256:" + pin.standard.profile))(t)
	receipt.Binary = testutil.ArtifactID(t, artifact.KindFile, "binary")
	for _, name := range []string{"ids.i32", "hidden.f32", "noise.f32", "sigmas.f32", "velocity.f32", "latent.f32", "output.png"} {
		if name == "output.png" {
			data = pixels.Bytes()
		}
		testcheck.NoError(t, os.WriteFile(filepath.Join(dir, name), data, 0600))
		receipt.Files[name] = testcheck.Must(artifact.IdentifyBytes(artifact.KindFile, data))(t)
	}
	replay := func(base string) error {
		receipt.Base = base
		testcheck.NoError(t, jsonfile.Write(filepath.Join(dir, "render.json"), receipt, 0600))
		return runEvaluationCommand("-render-klein", "cup", "-seed", "42", "-render-set", "width=16,height=16", "-reference-render", dir)
	}
	testcheck.NoError(t, replay(receipt.Base))
	saved := strings.Repeat("a", 40)
	for _, base := range []string{"", "broken", saved} {
		if err := replay(base); err == nil {
			t.Errorf("credited %q as current", base)
		}
	}
}

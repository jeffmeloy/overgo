//go:build modeltest

package main

import (
	"encoding/json"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"strings"
	"testing"
	"unicode"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/evaluation"
	"overgo/internal/jsonfile"
	"overgo/internal/modelrecipe"
	"overgo/internal/overgodb"
	"overgo/internal/overgodbtest"
	"overgo/internal/pilot"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
	"overgo/internal/scorecard"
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
	kreaPermuted         = "23a4e66d59703f99ab5a86c3924495f50e66325bc10a9ebbe9c4936aa7daf77b"
)

// TestKleinAuditSupply replays the pinned exclusions without drawing or judging.
func TestKleinAuditSupply(t *testing.T) {
	t.Chdir(testcheck.RepoRoot(t))
	roots := testcheck.Must(dataroot.Resolve())(t)
	path := roots.Dataset("tifa_v1.0", "tifa_v1.0_question_answers.json")
	// Replay the exported requests and weight receipt in a private store.
	local, store := overgodbtest.DataRoot(t)
	testcheck.NoError(t, os.CopyFS(local.References("tifa"), os.DirFS(roots.References("tifa"))))
	var batch artifact.Batch
	testcheck.NoError(t, jsonfile.DecodeStrict(roots.References("heldout-readings", kreaPermuted+".json"), &batch))
	testcheck.Must(store.Commit(t.Context(), batch))(t)
	var audit pilot.WeightAudit
	testcheck.NoError(t, jsonfile.DecodeStrict(filepath.Join(roots.RoleRoot(dataroot.RoleExperiments), "control-study", "a6d3f3b506edc67c", "weight-1c4c6dda", "result.json"), &audit))
	receipt := audit.Receipt
	audit.Receipt = artifact.ID{}
	content := testcheck.Must(artifact.JSONContent(artifact.JSONContract(artifact.KindEvidence, "overgo/pilot-weight-audit/v1"), audit))(t)
	if content.Descriptor.ID != receipt {
		t.Fatal("changed weight receipt")
	}
	testcheck.Must(store.Commit(t.Context(), artifact.Batch{Key: "weight-audit", Contents: []artifact.Content{content}}))(t)
	out := testcheck.Must(os.CreateTemp(t.TempDir(), "power"))(t)
	stdout := os.Stdout
	os.Stdout = out
	err := kleinPower(local, path, 7198)
	os.Stdout = stdout
	testcheck.NoError(t, out.Close())
	testcheck.NoError(t, err)
	report := testcheck.Must(os.ReadFile(out.Name()))(t)
	if !strings.Contains(string(report), "inapplicable: fixed Hoeffding audit needs 7198 families, at most 3657 remain for "+heldoutTIFASelection) {
		t.Fatalf("missing pinned audit disposition in %s", report)
	}
}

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
	// judged is what the plan of each reading must share: who answered each picture's questions, and how they were scored.
	var judged judging
	for _, generator := range [3]struct{ name, original, permuted string }{
		{"krea-2-turbo", "2860f363caa75685ef2a53051faac9bfff69a7cbfdda897add4625f0dc5ad43a", kreaPermuted},
		{"sensenova", "6ad91c7eeb88e614501333bfb61a2c21f0f90811188728991fc79b4cc5b63976", "28d17843e893ac48e40a2806c6dc7be6f3bd88fd6363d771a0531c5beacc24f3"},
		{"moss-image-sft", "1126abb86ccbfa4405115a8cdc872f7d0d108fb68717398a3c0f54552393aa33", "02e7d4f4c4a3aba38b7bd07c003aed786419cf11731eac30fc2fdc9cce8630e8"},
	} {
		name := generator.name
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
		testcheck.NoError(t, strictjson.DecodeBytes(testcheck.Must(os.ReadFile(dataroot.ReadPath(directory+"-suite.json")))(t), &suite))
		if want := testcheck.Must(evaluation.BuildTIFAQuestions(sample.Items, pictured, suite.Judge))(t); !reflect.DeepEqual(suite, want) {
			t.Errorf("the suite of %s does not ask the sample's questions about the pictures it drew", filepath.Base(directory))
			continue
		}

		// Keep the original reading. Reorder the choices for the same judge on exactly the same pictures.
		permuted := testcheck.Must(evaluation.BuildPermutedTIFAQuestions(sample.Items, pictured, suite.Judge))(t)
		for _, panel := range []struct {
			order, digest string
			questions     evaluation.GeneratedAnswerSuite
			constants     map[string]int
		}{
			{"original", generator.original, suite, map[string]int{"A": 398, "B": 4}},
			{"permuted", generator.permuted, permuted, map[string]int{"A": 180, "B": 164, "C": 26, "D": 32}},
		} {
			raw := testcheck.Must(json.Marshal(panel.questions))(t)
			store, e, b := heldoutReading(t, panel.digest, directory, raw)
			run := testcheck.Must(runrecord.RequireRun(t.Context(), store, e.Run))(t)
			if e.Recipe != drawn.Recipe || len(run.Inputs) == 0 || run.Inputs[0] != e.Plan || len(run.Outputs) != 1 || run.Outputs[0] != e.Report {
				t.Fatalf("%s has a different recipe, plan or output in run %s", name, e.Run)
			}
			testcheck.NoError(t, judgedRender(e.Evaluation, b.Media, b.Scorer, drawn, &judged))
			pictures := map[artifact.ID]bool{}
			for _, input := range b.Media {
				pictures[input.Producer] = true
			}
			if len(b.Media) != heldoutTIFAQuestions || len(pictures) != heldoutTIFAFamilies || len(panel.questions.Cases) != heldoutTIFAQuestions {
				t.Fatalf("%s has %d questions, %d inputs and %d pictures", name, len(panel.questions.Cases), len(b.Media), len(pictures))
			}
			controls := map[string]int{}
			for _, q := range panel.questions.Cases {
				if len(q.Answers) != 1 {
					t.Fatalf("%s has %d keys", q.Name, len(q.Answers))
				}
				controls[q.Answers[0]]++
			}
			if !reflect.DeepEqual(controls, panel.constants) {
				t.Errorf("%s %s constant answers score %v, want %v", name, panel.order, controls, panel.constants)
			}
			report := testcheck.Must(evaluation.RequireGeneratedAnswerReport(t.Context(), store, e.Report))(t)
			count := checkHeldoutAnswers(t, panel.questions, report)
			if report.Plan != e.Plan || report.Dataset != e.Dataset || len(e.Metrics) == 0 || e.Metrics[0].Name != "accuracy" || e.Metrics[0].Value != report.Accuracy {
				t.Fatalf("%s reported accuracy %v under %s, expected %v under %s", name, report.Accuracy, report.Plan, e.Metrics, e.Plan)
			}
			t.Logf("%s %s %d/%d, constant scores %v, %s", name, panel.order, count, heldoutTIFAQuestions, controls, e.Evaluation)
		}
	}
}

// heldoutReading replays only the records read by the evidence verifier in a private store.
// The test needs neither a model nor access to the writable evaluation store.
func heldoutReading(t *testing.T, digest, root string, raw []byte) (*overgodb.Store, evaluation.EvaluationEvidence, evaluation.PlanBindings) {
	t.Helper()
	id := testcheck.Must(artifact.ParseID("evidence:sha256:" + digest))(t)

	roots := testcheck.Must(dataroot.Resolve())(t)
	var batch artifact.Batch
	testcheck.NoError(t, jsonfile.DecodeStrict(roots.References("heldout-readings", digest+".json"), &batch))
	store := overgodbtest.Open(t, t.TempDir())
	testcheck.Must(store.Commit(t.Context(), batch))(t)
	ctx := t.Context()
	e := testcheck.Must(evaluation.RequireEvaluationEvidence(ctx, store, id))(t)
	def := testcheck.Must(recipe.RequireDefinition(ctx, store, e.Recipe))(t)
	b := testcheck.Must(evaluation.LoadEvidencePlan(ctx, store, e.Plan))(t).Bindings()
	runtime := projectionRuntime{mediaFiles: &mediaFiles{root: root}}
	if len(b.Media) > 0 {
		runtime.identity = b.Media[0].Runtime
		// The frozen matching requests decode at 24 fps, up to 32 frames.
		runtime.policy.Interactive.Video.FPS, runtime.policy.Interactive.Video.MaxFrames = 24, 32
		if def.Task == recipe.TaskProjection && (runtime.identity.Projection != e.Recipe || runtime.identity.Model != def.Model) ||
			def.Task == recipe.TaskVQA && runtime.identity != (evaluation.MediaRuntime{Recipe: e.Recipe, Model: def.Model}) {
			t.Fatalf("media went to %+v for %s", runtime.identity, e.Recipe)
		}
	}
	var resolver evaluation.Runtime = runtime
	if def.Task == recipe.TaskImageGen {
		resolver = judgedRuntime{projectionRuntime: runtime, model: def.Model, recipe: e.Recipe, store: store}
	}
	env := testcheck.Must(runrecord.RequireEnvironment(ctx, store, e.Environment))(t)
	campaign := testcheck.Must(evaluation.NewIsolatedCampaign(store, resolver, modelrecipe.ProgramIdentity{Model: def.Model, Definition: e.ModelDefinition, Recipe: e.Recipe}, env, e.CodeCommit))(t)
	if def.Task == recipe.TaskProjection || def.Task == recipe.TaskImageGen {
		campaign = keepJudgedAnswers(campaign)
	}
	compiled := testcheck.Must(campaign.CompileSuite(ctx, raw))(t)
	if compiled.Plan().Identity() != e.Plan {
		t.Fatalf("suite, split, scorer or media differ from %s (got %s)", e.Plan, compiled.Plan().Identity())
	}
	return store, e, b
}

// checkHeldoutAnswers scores every raw answer against all accepted spellings, including alternate spellings of a pair.
func checkHeldoutAnswers(t *testing.T, suite evaluation.GeneratedAnswerSuite, report evaluation.GeneratedAnswerReport) int {
	t.Helper()
	if len(report.Observations) != len(suite.Cases) || len(suite.Cases) == 0 {
		t.Fatalf("got %d answers for %d questions", len(report.Observations), len(suite.Cases))
	}
	if !slices.Equal(suite.Transforms, []string{"trim-space", "lowercase"}) {
		t.Fatalf("unexpected answer transforms %v", suite.Transforms)
	}
	normalize := func(s string) string { return strings.ToLower(strings.TrimSpace(s)) }
	right, unread := 0, 0
	for i, a := range report.Observations {
		q := suite.Cases[i]
		answer := normalize(a.Raw)
		correct := slices.ContainsFunc(q.Answers, func(key string) bool { return normalize(key) == answer })
		if a.Name != q.Name || answer != a.Scored || correct != a.Accepted {
			t.Errorf("%s got %s %q scored as %q (%t), expected one of %q", q.Name, a.Name, a.Raw, a.Scored, a.Accepted, q.Answers)
		}
		if correct {
			right++
		}
		if answer == "" {
			unread++
		}
	}
	if report.Accuracy != float64(right)/float64(len(suite.Cases)) {
		t.Errorf("reported %v for %d of %d", report.Accuracy, right, len(suite.Cases))
	}
	t.Logf("%d empty answers among %d questions", unread, len(suite.Cases))
	return right
}

// descriptionChoice compares the exact fractions of shared words by cross multiplication.
// Each word in the response can account for at most one occurrence in a candidate.
func descriptionChoice(raw string, candidates []string) int {
	words := func(s string) []string {
		return strings.FieldsFunc(strings.ToLower(s), func(r rune) bool { return !unicode.IsLetter(r) && !unicode.IsDigit(r) })
	}
	answer := words(raw)
	choice, n, d := -1, 0, 1
	for i, text := range candidates {
		remaining := words(text)
		size := len(remaining) + len(answer)
		shared := 0
		for _, word := range answer {
			if j := slices.Index(remaining, word); j >= 0 {
				remaining = slices.Delete(remaining, j, j+1)
				shared++
			}
		}
		switch {
		case shared*d > n*size:
			choice, n, d = i, shared, size
		case shared*d == n*size:
			choice = -1
		}
	}
	return choice
}

// TestCaptionReceiptsCoverTheAdmittedSuites replays the five recipes' twelve readings.
// Shared clips keep the matching columns dependent. Only Gemma takes audio.
func TestCaptionReceiptsCoverTheAdmittedSuites(t *testing.T) {
	roots := testcheck.Must(dataroot.Resolve())(t)
	words := testcheck.Must(scorecard.DeclaredServedWords())(t)
	matching := []string{"image", "caption-matching", "images", "mixed"}
	for _, m := range [5]struct {
		name, recipe, directory string
		readings                []string
	}{
		{"Hy-Embodied-RxBrain-1.0", "24f6d5c81c752c600bf32907c8ca4b34379bf0e1910dd30f7d3014091e1fbcbb", "VidGen_frames_seed17_256", []string{
			"1b2c54fa22a9325ec490c97e6711c8cda605894686c3e38b8fbd9896c7205087",
		}},
		{"webssl-dino300m-full2b-224", "1fd5b3b31c8a2f3868ce4f98cc32d2e36f61ac6deeacd1ed0604dc1636faa7fe", "VidGen_scenes", []string{
			"2f57bf1f82192dcb72849897dc572592d198bc0537f1a3433d7151d1ad2cdf9c",
		}},
		{"gemma-4-E4B-it", "93a7a292326008703ddecd2c9290800b2d39778c976c5fa157e1a6a61aba378d", "VidGen_matching", []string{
			"5df706d91e67296aad6e762345386280a03d285f7ad18763995804a83dcbd113",
			"f69261400f490a975d67c19bf708673b84a831e30d6e49043351deef0a9de03a",
			"bb4139332709419b678dd077c612c02eba532c44c75bb3585110fa3662dd253b",
			"8249f2f8927b852fc50f320fcbf80d98030ba6fa498077686458d78716678af9",
		}},
		{"Qwen3.8-27B", "3303271c18bc20af25ff6ab592e21922d2b4dd7472af479ce2526ac8de99a01e", "VidGen_matching", []string{
			"18382ef308afbf6a62bcafcbad7e57a3a9316c8ec4aa04d98de779f97b2f221e",
			"f4da7e42bb0e946d8fccc711ce2f796be902a9d601e8a9333247c320babb1b9d",
			"6e12d058d22e1adba47396572b39cebfd5d6d8f0cdb5cef8a3d2a1f9bea065a1",
		}},
		{"Qwen3.8 Flash Next", "17b9e52f640c3f61f3a107c3d759b5fb422b68062a9a8b8e61c7605b1a201fca", "VidGen_matching", []string{
			"73e4884b931687105ce8215c950cc3e1cd07357f254403cac485711333117490",
			"485c0280b0d5fe9c1dc528fa3821704827ebaafb66511786912f8b72a75facc9",
			"ffc8083f7655e8dca71b9dd7854ecc2749360e17ff0a6a238e28ffca1fa22c7e",
		}},
	} {
		sets := matching[:3]
		switch m.name {
		case "Hy-Embodied-RxBrain-1.0":
			sets = []string{"frame"}
		case "webssl-dino300m-full2b-224":
			sets = []string{"scene-retrieval"}
		case "gemma-4-E4B-it":
			sets = matching
		}
		if len(m.readings) != len(sets) {
			t.Fatalf("%s has %d readings for %v", m.name, len(m.readings), sets)
		}
		for i, name := range sets {
			t.Run(m.name+"/"+name, func(t *testing.T) {
				root := roots.Dataset(m.directory)
				raw := testcheck.Must(os.ReadFile(dataroot.ReadPath(filepath.Join(root, name+"-suite.json"))))(t)
				var suite struct{ Source string }
				testcheck.NoError(t, json.Unmarshal(raw, &suite))
				if _, ok := words.MeasureOf(scorecard.Cell{Measure: suite.Source}); !ok {
					t.Errorf("the served table cannot describe %s", suite.Source)
				}
				store, e, _ := heldoutReading(t, m.readings[i], root, raw)
				if e.Recipe.DigestHex() != m.recipe {
					t.Fatalf("unexpected recipe %s", e.Recipe)
				}
				report := testcheck.Must(evaluation.RequireContent(t.Context(), store, e.Report))(t)
				right, total := captionScore(t, root, name, raw, report.Data, e)
				if len(e.Metrics) == 0 || e.Metrics[0].Name != "accuracy" || e.Metrics[0].Value != float64(right)/float64(total) {
					t.Errorf("got %+v for %d of %d", e.Metrics, right, total)
				}
				t.Logf("%d/%d %s", right, total, e.Evaluation)
			})
		}
	}
}

// captionScore recomputes each task's numerator and checks its own denominator.
func captionScore(t *testing.T, root, name string, raw, data []byte, e evaluation.EvaluationEvidence) (right, total int) {
	t.Helper()
	var report struct {
		Plan, Dataset artifact.ID
		Accuracy      float64
		Observations  []struct {
			Name, Raw string
			Chosen    int
			Accepted  bool
		}
		Queries, Correct int
		Nearest          map[string]string
	}
	testcheck.NoError(t, json.Unmarshal(data, &report))
	if report.Plan != e.Plan || report.Dataset != e.Dataset {
		t.Fatalf("report for plan %s and dataset %s, want %s and %s", report.Plan, report.Dataset, e.Plan, e.Dataset)
	}
	switch name {
	case "frame":
		var suite evaluation.DescriptionMatchingSuite
		testcheck.NoError(t, strictjson.DecodeBytes(raw, &suite))
		total = len(suite.Cases)
		if total != 256 || len(report.Observations) != total {
			t.Fatalf("got %d descriptions of %d frames, want 256", len(report.Observations), total)
		}
		tied, empty := 0, 0
		for i, a := range report.Observations {
			q := suite.Cases[i]
			choice := descriptionChoice(a.Raw, q.Candidates)
			if a.Name != q.Name || a.Chosen != choice || a.Accepted != (choice == q.Answer) {
				t.Errorf("%s chose %d from %q, want %d", q.Name, a.Chosen, a.Raw, choice)
			}
			if choice == q.Answer {
				right++
			}
			if choice == -1 {
				tied++
			}
			if strings.TrimSpace(a.Raw) == "" {
				empty++
			}
		}
		t.Logf("%d unmatched, %d empty", tied, empty)
	case "scene-retrieval":
		var suite evaluation.ImageRetrievalSuite
		testcheck.NoError(t, strictjson.DecodeBytes(raw, &suite))
		groups := map[string]int{}
		byName := map[string]string{}
		for _, q := range suite.Cases {
			id := testcheck.Must(artifact.IdentifyFile(artifact.KindFile, dataroot.ReadPath(filepath.Join(root, q.Image))))(t)
			if id.DigestHex()+".png" != q.Image {
				t.Fatalf("wrong image for %s", q.Name)
			}
			groups[q.Group]++
			byName[q.Name] = q.Group
		}
		for query, group := range byName {
			if groups[group] < 2 {
				continue
			}
			total++
			found := report.Nearest[query]
			if found == query || byName[found] == "" {
				t.Fatalf("invalid neighbour %q for %s", found, query)
			}
			if byName[found] == group {
				right++
			}
		}
		if total != 83 || len(byName) != 483 || len(groups) != 441 || len(suite.Cases)-total != 400 ||
			len(report.Nearest) != total || report.Queries != total || report.Correct != right {
			t.Fatalf("retrieval has %d/%d from %d pictures, reported %d/%d", right, total, len(suite.Cases), report.Correct, report.Queries)
		}
	default:
		var suite evaluation.GeneratedAnswerSuite
		var answers evaluation.GeneratedAnswerReport
		testcheck.NoError(t, strictjson.DecodeBytes(raw, &suite))
		testcheck.NoError(t, strictjson.DecodeBytes(data, &answers))
		total = len(suite.Cases)
		if total != 64 {
			t.Fatalf("got %d questions, want 64", total)
		}
		return checkHeldoutAnswers(t, suite, answers), total
	}
	if report.Accuracy != float64(right)/float64(total) {
		t.Errorf("reported %v for %d/%d", report.Accuracy, right, total)
	}
	return right, total
}

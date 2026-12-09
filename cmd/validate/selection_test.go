package main

import (
	"bytes"
	"encoding/json"
	"maps"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/evaluation"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
	"overgo/internal/scorecard"
	"overgo/internal/scorecard/metric"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// recipeModule is a module of its own whose cmd/recipe does nothing, the command a serving or proof cell names: a test
// that runs cells lists the module's packages, and links that command, there. Run on this checkout, go test kept the
// package's pass under the identity of the whole tree, which every commit changes (SQA-721).
func recipeModule(t *testing.T) string {
	t.Helper()
	root := t.TempDir()
	testcheck.WriteTextFile(t, root, "go.mod", "module overgo\n\ngo 1.26\n")
	testcheck.WriteTextFile(t, root, "cmd/recipe/main.go", "package main\n\nfunc main() {}\n")
	return root
}

// fixtureRepository writes a repository of one commit, which a test promotes,
// and returns its root with that commit.
func fixtureRepository(t *testing.T) (root, head string) {
	t.Helper()
	root = t.TempDir()
	testcheck.NoError(t, os.WriteFile(filepath.Join(root, "notes.md"), []byte("fixture\n"), 0o644))
	for _, arguments := range [][]string{{"init", "-q"}, {"add", "-A"}, {"commit", "-q", "-m", "fixture"}, {"rev-parse", "HEAD"}} {
		command := exec.Command("git", append([]string{"-c", "user.name=fixture", "-c", "user.email=fixture@example.com"}, arguments...)...)
		command.Dir = root
		output, err := command.CombinedOutput()
		if err != nil {
			t.Fatalf("git %v: %v: %s", arguments, err, output)
		}
		head = strings.TrimSpace(string(output))
	}
	return root, head
}

// TestCycleRunsWhatPromotionCompares scopes the cells that run, every
// activated cell, to what the scorecard compares. The newest scorecard,
// published beside the store, measured the fixture repository's commit; its one row holds the model's held-out
// accuracy on store/mmlu-pro under the chat template. The model's guard,
// serving cell and training proof run and block promotion, and so does its
// mmlu-pro, the compared contract, which takes the chat template the
// baseline compares though its newest record ran raw. Its bbh and its
// ifeval, compared by no baseline, run in the background,
// each saying why, and a benchmark another model's declaration excludes is
// skipped. A baseline that retains another held-out
// contract beside its headline, raw completion on mmlu-pro or the chat
// template on ifeval, blocks promotion on that contract too, whichever of
// them is the headline, while a benchmark no contract names stays in the
// background. Without a baseline every benchmark is background. A blocking
// run leaves the background cells alone, and -run -background runs them
// alone.
func TestCycleRunsWhatPromotionCompares(t *testing.T) {
	t.Parallel()
	root, promoted := fixtureRepository(t)
	store := filepath.Join(t.TempDir(), "overgodb-store")
	model, source := testutil.ArtifactID(t, artifact.KindModel, "compared"), testutil.ArtifactID(t, artifact.KindEvidence, "compared")
	chat, raw := evaluation.PromptingChatTemplate.Label(), evaluation.PromptingRawCompletion.Label()
	cells := map[metric.Name]scorecard.Cell{}
	for _, column := range metric.Columns {
		cells[column] = scorecard.Cell{Value: 1, Source: source}
	}
	cells[metric.Quality] = scorecard.Cell{Value: 0.5, Label: "accuracy, store/mmlu-pro (chat-template)", Source: source, Direction: runrecord.DirectionMaximize,
		Contract: scorecard.Contract{Metric: "accuracy", Origin: "evaluation", Suite: "store/mmlu-pro", Protocol: chat}}
	row := scorecard.Row{Model: model, Name: "compared", Task: recipe.TaskInference, Cells: cells}
	if _, err := scorecard.Publish(scorecard.Directory(store), time.Now(), scorecard.Record{Commit: promoted, Machine: testcheck.Must(runrecord.ThisMachine())(t), Rows: []scorecard.Row{row}}); err != nil {
		t.Fatal(err)
	}
	baseline, err := reachedFrom(t.Context(), t.TempDir(), store)
	if err != nil || baseline == nil || baseline.Commit != promoted {
		t.Fatalf("the newest scorecard beside the store was not read: %+v, %v", baseline, err)
	}

	cell := func(id artifact.ID, task recipe.Task, validation, protocol string) ModelValidation {
		return ModelValidation{
			Model: id, ModelName: "compared", Kind: task, Validation: validation,
			Recipe: testutil.ArtifactID(t, artifact.KindRecipe, id.String()+string(task)), Protocol: protocol,
		}
	}
	excluded := cell(testutil.ArtifactID(t, artifact.KindModel, "excluded"), recipe.TaskInference, "mmlu-pro", raw)
	excluded.Inapplicable = "it declares dna"
	registered := []ModelValidation{
		cell(model, recipe.TaskInference, guardValidation, ""), cell(model, recipe.TaskInference, servingValidation, ""),
		validationCells(cell(model, recipe.TaskInference, "mmlu-pro", ""))[0], validationCells(cell(model, recipe.TaskInference, "mmlu-pro", ""))[1],
		cell(model, recipe.TaskInference, "bbh", raw),
		cell(model, recipe.TaskInference, "ifeval", chat), cell(model, recipe.TaskTraining, "training-proof", ""),
		excluded,
	}
	if compared := compareContracts(slices.Clone(registered), baseline); len(compared) != len(registered) || !slices.Equal([]string{compared[2].Protocol, compared[3].Protocol, compared[4].Protocol, compared[5].Protocol}, []string{raw, chat, raw, chat}) {
		t.Fatalf("mmlu-pro, read under both its protocols, bbh and ifeval take protocols %+v; want each kept, the compared chat-template reading among them, and no cell added", compared[2:6])
	}
	selected := func(baseline *scorecard.Record) Plan {
		return SelectValidation(Inputs{Registered: compareContracts(slices.Clone(registered), baseline), Scorecard: baseline})
	}
	// scheduled names each cell of a bucket by its validation and, for a
	// benchmark, the protocol it runs under.
	scheduled := func(bucket []Selected, scope string) []string {
		var validations []string
		for _, sel := range bucket {
			if !strings.HasPrefix(sel.Promotion, scope+": ") {
				t.Errorf("%s is scheduled %s but says %q", sel.Validation, scope, sel.Promotion)
			}
			validations = append(validations, strings.TrimSpace(sel.Validation+" "+sel.Protocol))
		}
		slices.Sort(validations)
		return validations
	}

	// The baseline holds the model to every held-out contract it measured,
	// the headline and each retained beside it, whichever is the headline:
	// each compared family runs and blocks under each compared protocol, and
	// a benchmark no baseline contract names runs in the background.
	retaining := func(headline scorecard.Contract, others ...scorecard.Contract) *scorecard.Record {
		retained := *baseline
		retained.Rows = slices.Clone(baseline.Rows)
		retained.Rows[0].Cells = maps.Clone(retained.Rows[0].Cells)
		quality := func(contract scorecard.Contract) scorecard.Cell {
			cell := retained.Rows[0].Cells[metric.Quality]
			cell.Contract = contract
			return cell
		}
		retained.Rows[0].Cells[metric.Quality] = quality(headline)
		for _, other := range others {
			retained.Rows[0].Heldout = append(retained.Rows[0].Heldout, quality(other))
		}
		return &retained
	}
	contract := func(suite, protocol string) scorecard.Contract {
		return scorecard.Contract{Metric: "accuracy", Origin: "evaluation", Suite: suite, Protocol: protocol}
	}
	for _, scenario := range []struct {
		name                 string
		baseline             *scorecard.Record
		blocking, background []string
	}{
		{name: "the headline compared", baseline: baseline,
			blocking: []string{guardValidation, "mmlu-pro " + chat, servingValidation, "training-proof"}, background: []string{"bbh " + raw, "ifeval " + chat, "mmlu-pro " + raw}},
		{name: "a retained protocol compared beside the headline", baseline: retaining(contract("store/mmlu-pro", chat), contract("store/mmlu-pro", raw)),
			blocking: []string{guardValidation, "mmlu-pro " + chat, "mmlu-pro " + raw, servingValidation, "training-proof"}, background: []string{"bbh " + raw, "ifeval " + chat}},
		{name: "the headline and a retained protocol reordered", baseline: retaining(contract("store/mmlu-pro", raw), contract("store/mmlu-pro", chat)),
			blocking: []string{guardValidation, "mmlu-pro " + chat, "mmlu-pro " + raw, servingValidation, "training-proof"}, background: []string{"bbh " + raw, "ifeval " + chat}},
		{name: "a retained family compared beside the headline", baseline: retaining(contract("store/mmlu-pro", chat), contract("store/ifeval", chat)),
			blocking: []string{guardValidation, "ifeval " + chat, "mmlu-pro " + chat, servingValidation, "training-proof"}, background: []string{"bbh " + raw, "mmlu-pro " + raw}},
		{name: "no baseline", baseline: nil,
			blocking: []string{guardValidation, servingValidation, "training-proof"}, background: []string{"bbh " + raw, "ifeval " + chat, "mmlu-pro " + chat, "mmlu-pro " + raw}},
	} {
		plan := selected(scenario.baseline)
		blocking, background := scheduled(plan.Run, "blocking"), scheduled(plan.Background, "background")
		if !slices.Equal(blocking, scenario.blocking) || !slices.Equal(background, scenario.background) {
			t.Errorf("%s: promotion waits on %v and not on %v, want %v and not %v", scenario.name, blocking, background, scenario.blocking, scenario.background)
			continue
		}
		for _, sel := range slices.Concat(plan.Run, plan.Background) {
			if !benchmark(sel.ModelValidation) {
				continue
			}
			if measured := "store/" + sel.Validation + " (" + sel.Protocol + ")"; scenario.baseline != nil &&
				!strings.HasPrefix(sel.Promotion, "blocking: the scorecard compares accuracy on "+measured) &&
				!(strings.HasPrefix(sel.Promotion, "background: the scorecard compares accuracy on ") && strings.HasSuffix(sel.Promotion, ", not "+sel.Validation+" ("+sel.Protocol+")")) {
				t.Errorf("%s: %s does not say which contract the baseline compares: %q", scenario.name, sel.Validation, sel.Promotion)
			}
		}
	}

	plan := selected(baseline)
	if plan.Scorecard != baseline.Name || len(plan.SkipInappropriate) != 1 || plan.SkipInappropriate[0].Model != excluded.Model {
		t.Fatalf("scorecard %q (want %q), skipped %+v: the excluded benchmark was not skipped", plan.Scorecard, baseline.Name, plan.SkipInappropriate)
	}
	names := func(bucket []Selected) []string {
		var validations []string
		for _, sel := range bucket {
			validations = append(validations, sel.Validation)
		}
		return validations
	}

	var out bytes.Buffer
	for scope, want := range map[runScope][]string{scopeCycle: names(plan.Run), scopeCells: names(plan.Run), scopeBackground: names(plan.Background), scopeLanes: nil} {
		// No cell has a location, so each is reported unbound and none starts.
		err := executeRun(t.Context(), &out, root, store, nil, plan, scope)
		for _, validation := range []string{guardValidation, servingValidation, "mmlu-pro", "training-proof", "bbh", "ifeval"} {
			if named := err != nil && strings.Contains(err.Error(), "compared "+validation+":"); named != slices.Contains(want, validation) {
				t.Fatalf("scope %d took %s: %v, want only %v", scope, validation, err, want)
			}
		}
	}
	for _, flags := range []struct{ background, cells, lanes, preflight bool }{{true, true, false, false}, {true, false, true, false}, {false, true, true, false}, {false, true, false, true}, {false, false, true, true}} {
		if _, err := runScopeOf(flags.background, flags.cells, flags.lanes, flags.preflight); err == nil {
			t.Errorf("flags %+v select one run, want them refused", flags)
		}
	}
}

// TestEveryComparedContractHasACell holds promotion to a fresh measurement of
// every held-out contract the scorecard compares, whatever family
// its suite is. The baseline compares a text model on store/mmlu under the
// chat template, a family no inference activation is benchmarked on by
// default; a DNA model on store/dna; another text model on store/mmlu-pro;
// and a projection on a set outside the derived catalog. Each compared
// contract is one blocking cell under the
// protocol compared, re-run by one evaluate worker on its family; the DNA
// model's declaration skips its text suites but never dna; the other
// benchmarks run in the background; and the projection gains no benchmark.
func TestEveryComparedContractHasACell(t *testing.T) {
	t.Parallel()
	const store = "C:/stores/selected"
	chat, raw := evaluation.PromptingChatTemplate.Label(), evaluation.PromptingRawCompletion.Label()
	var suites []evaluation.CompiledSuite
	for _, family := range []string{"mmlu", "mmlu-pro", "bbh", "ifeval", "dna"} {
		data := testcheck.Must(json.Marshal(evaluation.ExactSuite{Schema: "fixture/exact", Source: "store/" + family, Cases: []evaluation.ExactCase{
			{Name: "one", Prompt: "fixture input", MaxTokens: 2, Text: "ok", PromptTokens: 2, GeneratedTokens: 2},
		}}))(t)
		suite := testcheck.Must(evaluation.CompileSuite(data, evaluation.ListingAuthorities()))(t)
		suites = append(suites, suite)
	}

	source := testutil.ArtifactID(t, artifact.KindEvidence, "baseline")
	baseline := &scorecard.Record{Name: "baseline"}
	var registered []ModelValidation
	for _, row := range []struct {
		name, modality, suite, protocol string
		task                            recipe.Task
	}{
		{"Qwen3.8-27B", "", "store/mmlu", chat, recipe.TaskInference},
		{"Carbon-500M", "dna", "store/dna", raw, recipe.TaskInference},
		{"Qwen3.5-4B", "", "store/mmlu-pro", chat, recipe.TaskInference},
		{"gemma-4-E4B-it", "", testutil.ArtifactID(t, artifact.KindDataset, "captions").String(), raw, recipe.TaskProjection},
	} {
		model, activation := testutil.ArtifactID(t, artifact.KindModel, row.name), testutil.ArtifactID(t, artifact.KindRecipe, row.name+"/"+string(row.task))
		baseline.Rows = append(baseline.Rows, scorecard.Row{Model: model, Name: row.name, Task: row.task, Recipe: activation, Cells: map[metric.Name]scorecard.Cell{
			metric.Quality: {Value: 0.5, Source: source, Contract: scorecard.Contract{Metric: "accuracy", Origin: "evaluation", Suite: row.suite, Protocol: row.protocol}},
		}})
		for _, validation := range kindValidation(row.task) {
			registered = append(registered, ModelValidation{
				Model: model, ModelName: row.name, Location: "C:/models/" + row.name + ".gguf", Kind: row.task, Modality: row.modality,
				Recipe: activation, Validation: validation,
			})
		}
	}
	registered = compareContracts(registered, baseline)

	// Each benchmark is bound by its family's suite in the catalog and the
	// model's declared domains; no record measures any of them yet.
	catalog := benchmarkEvidence{suites: suites}
	for index, cell := range registered {
		if !benchmark(cell) {
			continue
		}
		bound := testcheck.Must(catalog.bind(t.Context(), nil, cell))(t)
		registered[index] = bound
	}
	plan := SelectValidation(Inputs{Registered: registered, Scorecard: baseline})

	benchmarks := func(bucket []Selected) []string {
		var cells []string
		for _, sel := range bucket {
			if benchmark(sel.ModelValidation) {
				cells = append(cells, sel.ModelName+" "+sel.Validation)
			}
		}
		slices.Sort(cells)
		return cells
	}
	if got, want := benchmarks(plan.Run), []string{"Carbon-500M dna", "Qwen3.5-4B mmlu-pro", "Qwen3.8-27B mmlu"}; !slices.Equal(got, want) {
		t.Fatalf("promotion waits on benchmarks %v, want the compared %v", got, want)
	}
	if got, want := benchmarks(plan.SkipInappropriate), []string{"Carbon-500M bbh", "Carbon-500M ifeval", "Carbon-500M mmlu-pro"}; !slices.Equal(got, want) {
		t.Fatalf("the DNA model's declaration skipped %v, want its text suites %v", got, want)
	}
	if got, want := benchmarks(plan.Background), []string{"Qwen3.5-4B bbh", "Qwen3.5-4B ifeval", "Qwen3.8-27B bbh", "Qwen3.8-27B ifeval", "Qwen3.8-27B mmlu-pro"}; !slices.Equal(got, want) {
		t.Fatalf("background benchmarks %v, want %v", got, want)
	}
	if projection := slices.IndexFunc(registered, func(cell ModelValidation) bool { return cell.Kind == recipe.TaskProjection }); len(registered) != 3*len(kindValidation(recipe.TaskInference))+2+1 ||
		registered[projection].Validation != "projection-proof" {
		t.Fatalf("the compared contracts added cells other than mmlu and dna: %+v", registered)
	}

	for _, row := range baseline.Rows[:3] {
		contract := row.Cells[metric.Quality].Contract
		at := slices.IndexFunc(plan.Run, func(sel Selected) bool {
			return sel.Model == row.Model && benchmark(sel.ModelValidation) && "store/"+sel.Validation == contract.Suite
		})
		if at < 0 {
			t.Fatalf("%s's compared %s has no blocking cell: run=%+v", row.Name, contract.Suite, plan.Run)
		}
		sel := plan.Run[at]
		if sel.Protocol != contract.Protocol || !strings.HasPrefix(sel.Promotion, "blocking: the scorecard compares accuracy on "+contract.Suite+" ("+contract.Protocol+")") {
			t.Fatalf("%s's %s cell runs under %s and says %q, want the compared %s", row.Name, sel.Validation, sel.Protocol, sel.Promotion, contract.Protocol)
		}
		name, args, err := reacquireCommand(sel.ModelValidation, store)
		want := []string{
			"run", "./cmd/evaluate", "-all", "-worker", "-model-path", sel.Location,
			"-family", sel.Validation,
		}
		if contract.Protocol == chat {
			want = append(want, "-protocol", chat)
		}
		if err != nil || name != "go" || !slices.Equal(args, want) {
			t.Fatalf("%s's %s re-runs as (%q, %v, %v), want go %v", row.Name, sel.Validation, name, args, err, want)
		}
	}
}

// TestSelectValidation covers every decision branch of the pure selection:
// every activated cell its model's declaration does not exclude runs, every
// cycle, whatever it last recorded. A guard whose record measured today's
// digest, a serving cell with a measured attempt, a DNA model's smoke run and
// a benchmark whose record succeeded run as one that recorded nothing does,
// and no benchmark's command names a record to replay, whatever made it
// run; operator-owned, registered-inactive and inapplicable cells are
// accounted for; and every bucket is ordered cheapest first.
func TestSelectValidation(t *testing.T) {
	t.Parallel()
	const store = "C:/stores/selected"
	cell := func(name, validation string, cost int64) ModelValidation {
		return ModelValidation{
			Model: testutil.ArtifactID(t, artifact.KindModel, name), ModelName: name, Location: "C:/models/" + name + ".gguf",
			Kind: recipe.TaskInference, Modality: "text", Validation: validation,
			Recipe: testutil.ArtifactID(t, artifact.KindRecipe, name), Cost: cost,
		}
	}
	digest, unmeasured, served := cell("digest", guardValidation, 10), cell("unmeasured", guardValidation, 5), cell("served", servingValidation, 20)
	dna := cell("dna", guardValidation, 3)
	dna.Modality = dnaModality
	succeeded, stale, unrecorded := cell("succeeded", "mmlu-pro", 1200), cell("stale", "mmlu-pro", 30), cell("unrecorded", "mmlu-pro", 40)
	stale.Stale = "its recipe was replaced"
	excluded := cell("excluded", "mmlu-pro", 1)
	excluded.Inapplicable = "it declares dna"
	operated := cell("operated", "mmlu-pro-full", 0)
	operated.OperatorOnly, operated.OperatorReason = true, "full 27B MMLU-Pro is operator-launched"
	plan := SelectValidation(Inputs{Registered: []ModelValidation{
		succeeded, digest, unmeasured, served, dna, stale, unrecorded, operated, excluded,
		{Model: testutil.ArtifactID(t, artifact.KindModel, "carbon"), ModelName: "Carbon-500M"},
		{Model: testutil.ArtifactID(t, artifact.KindModel, "livetrain"), ModelName: "livetrain", Kind: recipe.TaskTraining},
	}})

	names := func(bucket []Selected) string {
		var listed []string
		for _, sel := range bucket {
			listed = append(listed, sel.ModelName)
		}
		return strings.Join(listed, " ")
	}
	for _, bucket := range []struct{ name, got, want string }{
		{"run", names(plan.Run), "dna unmeasured digest served"},
		{"background", names(plan.Background), "stale unrecorded succeeded"},
		{"operator-owned", names(plan.OperatorOwned), "operated"},
		{"registered-inactive", names(plan.RegisteredInactive), "Carbon-500M"},
		{"skip-inappropriate", names(plan.SkipInappropriate), "livetrain excluded"},
	} {
		if bucket.got != bucket.want {
			t.Errorf("%s holds %q, want %q", bucket.name, bucket.got, bucket.want)
		}
	}
	for _, sel := range plan.Run {
		if sel.Reason != "run: re-acquired every cycle" {
			t.Errorf("%s runs for %q, want every cycle", sel.ModelName, sel.Reason)
		}
	}
	if !strings.Contains(plan.Background[0].Reason, "the activation is stale") {
		t.Errorf("the stale benchmark runs for %q, want its stale activation said", plan.Background[0].Reason)
	}
	for _, sel := range slices.Concat(plan.Run, plan.Background) {
		_, args, err := reacquireCommand(sel.ModelValidation, store)
		if err != nil || slices.Contains(args, "-replay") {
			t.Errorf("%s re-runs as %v, %v, want a command that names no record to replay", sel.ModelName, args, err)
		}
	}
}

// TestSelectValidationStableEmpty proves an empty registration set yields empty,
// non-nil buckets (a clean commit with nothing to run reads as covered).
func TestSelectValidationStableEmpty(t *testing.T) {
	t.Parallel()
	plan := SelectValidation(Inputs{})
	if plan.Run == nil || plan.Background == nil || plan.SkipInappropriate == nil || len(plan.Run) != 0 {
		t.Fatalf("empty plan not clean: %+v", plan)
	}
}

// TestAFullRunMeasuresTheModelsItWasGiven holds a full run to the models it is given: a chosen model is measured again,
// a trained model takes its one measurement and a model the scorecard holds no reading of its first, while a model read
// before and not chosen is left out, its last reading standing, with a reason that says how to measure it.
func TestAFullRunMeasuresTheModelsItWasGiven(t *testing.T) {
	t.Parallel()
	model := func(name string) artifact.ID { return testutil.ArtifactID(t, artifact.KindModel, name) }
	chosen, unchosen, trained, unread := model("chosen"), model("read before"), model("trained"), model("never read")
	cell := func(id artifact.ID) ModelValidation {
		return ModelValidation{
			Model: id, ModelName: id.String(), Location: "C:/models/m.gguf", Kind: recipe.TaskInference, Modality: "text",
			Validation: servingValidation, Recipe: testutil.ArtifactID(t, artifact.KindRecipe, "served"),
		}
	}
	newlyTrained := cell(trained)
	newlyTrained.Trained = true
	read := func(id artifact.ID) scorecard.Row {
		return scorecard.Row{Model: id, Task: recipe.TaskInference, Cells: map[metric.Name]scorecard.Cell{
			metric.Throughput: {Value: 1, Source: testutil.ArtifactID(t, artifact.KindEvidence, "read "+id.String())},
		}}
	}
	baseline := &scorecard.Record{Rows: []scorecard.Row{read(chosen), read(unchosen), read(trained), {Model: unread, Task: recipe.TaskInference}}}
	every := SelectValidation(Inputs{Registered: []ModelValidation{cell(chosen), cell(unchosen), newlyTrained, cell(unread)}, Scorecard: baseline})
	plan := every.Chosen(func(mv ModelValidation) bool { return mv.Model == chosen }, baseline)
	var measured []artifact.ID
	for _, sel := range slices.Concat(plan.Run, plan.Background) {
		measured = append(measured, sel.Model)
	}
	if want := []artifact.ID{chosen, trained, unread}; !slices.Equal(slices.SortedFunc(slices.Values(measured), artifact.CompareID), slices.SortedFunc(slices.Values(want), artifact.CompareID)) {
		t.Fatalf("a full run given one model measures %v, want the chosen, the newly trained and the never read", measured)
	}
	if len(plan.NotChosen) != 1 || plan.NotChosen[0].Model != unchosen || !strings.Contains(plan.NotChosen[0].Reason, measuredModelsFile) {
		t.Fatalf("a full run leaves out %+v, want the model read before and not chosen, with a reason naming the list", plan.NotChosen)
	}
	if len(every.Run)+len(every.Background) != 4 || len(every.NotChosen) != 0 {
		t.Fatalf("a run given no list measures %d cells and leaves out %d, want every model's", len(every.Run)+len(every.Background), len(every.NotChosen))
	}
}

// TestATrainingProofTakenAnywhereStandsHere holds a trained model measured on another machine to its training proof
// standing here, since a proof shows the training reproduces, which no machine changes, and to its other cells being
// measured on this machine (SQA-696): vision-bridge-9b's proofs, run on Windows through the caption-projector route,
// were refused on Linux once the measured mark named its machine, and stopped the cycle at its preflight (2026-12-09).
func TestATrainingProofTakenAnywhereStandsHere(t *testing.T) {
	t.Parallel()
	model := testutil.ArtifactID(t, artifact.KindModel, "trained elsewhere")
	cell := func(validation string) ModelValidation {
		return ModelValidation{Model: model, ModelName: validation, Location: "/models/m.gguf", Kind: recipe.TaskInference, Modality: "text",
			Validation: validation, Recipe: testutil.ArtifactID(t, artifact.KindRecipe, "served"), Trained: true, MeasuredAnywhere: true}
	}
	plan := SelectValidation(Inputs{Registered: []ModelValidation{cell(trainingProof), cell(servingValidation)}})
	if len(plan.MeasuredOnce) != 1 || plan.MeasuredOnce[0].Validation != trainingProof || len(plan.Run) != 1 || plan.Run[0].Validation != servingValidation {
		t.Fatalf("a model trained and measured on another machine leaves out %+v and runs %+v; want its training proof left out and its serving cell run", plan.MeasuredOnce, plan.Run)
	}
}

// TestATrainedModelIsMeasuredOnce: a trained model not yet measured runs every cell in a run of every model, and
// validate -trained runs those cells alone, the background ones too. Its measurement counts only when every cell of it was
// acquired. Measured, a run of every model leaves it out and says why, and a run that names it still measures it.
func TestATrainedModelIsMeasuredOnce(t *testing.T) {
	t.Parallel()
	model := testutil.ArtifactID(t, artifact.KindModel, "trained")
	other := testutil.ArtifactID(t, artifact.KindModel, "bought")
	cell := func(model artifact.ID, validation string) ModelValidation {
		return ModelValidation{
			Model: model, ModelName: validation, Location: "C:/models/m.gguf", Kind: recipe.TaskInference, Modality: "text",
			Validation: validation, Recipe: testutil.ArtifactID(t, artifact.KindRecipe, "served"),
		}
	}
	trained := func(measured bool, validation string) ModelValidation {
		mv := cell(model, validation)
		mv.Trained, mv.Measured = true, measured
		return mv
	}
	pending := SelectValidation(Inputs{Registered: []ModelValidation{
		trained(false, guardValidation), trained(false, servingValidation), trained(false, "exact"), cell(other, guardValidation),
	}})
	if len(pending.Run)+len(pending.Background) != 4 || len(pending.MeasuredOnce) != 0 ||
		slices.ContainsFunc(pending.Background, func(sel Selected) bool { return sel.Trained }) {
		t.Fatalf("a run of every model holds %+v and %+v, and %d left out", pending.Run, pending.Background, len(pending.MeasuredOnce))
	}
	only := pending.OnlyTrained()
	if len(only.Run) != 3 || len(only.Suites) != 0 || slices.ContainsFunc(only.Run, func(sel Selected) bool { return sel.Model != model }) {
		t.Fatalf("validate -trained runs %+v and suites %v, want the trained model's three cells alone", only.Run, only.Suites)
	}
	acquired := map[artifact.ID]int{model: len(only.Run) - 1}
	if got := measuredCells(only.Run, acquired); len(got) != 0 {
		t.Fatalf("a model with a cell not acquired reads as measured: %+v", got)
	}
	// A run narrowed to one validation acquires all it was asked for, which is not the model's measurement.
	narrow, err := pending.OnlyModel("trained", func(mv ModelValidation) bool { return mv.Model == model && mv.Validation == servingValidation })
	if err != nil || len(narrow.Run) != 1 {
		t.Fatalf("a run of one validation holds %+v (%v)", narrow.Run, err)
	}
	if got := measuredCells(narrow.Run, map[artifact.ID]int{model: 1}); len(got) != 0 {
		t.Fatalf("one validation of three reads as the model's measurement: %+v", got)
	}
	if left := pending.OnlyTrained(); len(left.Run) != len(only.Run) {
		t.Fatalf("after a narrowed run the model still owes %d cells, want %d", len(left.Run), len(only.Run))
	}
	acquired[model]++
	if got := measuredCells(only.Run, acquired); len(got) != 1 || got[0].Model != model {
		t.Fatalf("a model whose cells were all acquired reads %+v, want it once", got)
	}

	done := SelectValidation(Inputs{Registered: []ModelValidation{trained(true, guardValidation), trained(true, servingValidation), cell(other, guardValidation)}})
	if len(done.MeasuredOnce) != 2 || len(done.Run) != 1 || done.Run[0].Model != other {
		t.Fatalf("a run of every model holds %+v, want the measured trained model left out", done)
	}
	if reason := done.MeasuredOnce[0].Reason; !strings.Contains(reason, "measured once") {
		t.Fatalf("the plan says %q of a model it left out", reason)
	}
	if got := done.OnlyTrained(); len(got.Run) != 0 {
		t.Fatalf("validate -trained measures a measured model again: %+v", got.Run)
	}
	named, err := done.OnlyModel("trained", func(mv ModelValidation) bool { return mv.Model == model })
	if err != nil || len(named.Run) != 2 {
		t.Fatalf("a run that names the model holds %+v (%v), want its cells", named.Run, err)
	}
	filtered, err := pending.OnlyValidations([]string{servingValidation, guardValidation})
	if err != nil || len(filtered.Run) != 3 || len(filtered.Suites) != 0 {
		t.Fatalf("OnlyValidations(serving,guard) = %+v (%v), want 3 run cells and no suites", filtered.Run, err)
	}
	if _, err := pending.OnlyValidations([]string{"nonexistent"}); err == nil {
		t.Fatal("OnlyValidations(nonexistent) succeeded, want error")
	}
}

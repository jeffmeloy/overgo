package main

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"io"
	"os"
	"path"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/hfrepo"
	"overgo/internal/landing"
	"overgo/internal/modelartifact"
	"overgo/internal/modelrecipe"
	"overgo/internal/modelrecipetest"
	"overgo/internal/overgodbtest"
	"overgo/internal/recipe"
	"overgo/internal/safetensors"
	"overgo/internal/testcheck"
	"overgo/internal/testskip"
	"overgo/internal/testutil"
)

// TestReacquireCommand proves the bound guard command is fully determined by the
// cell and the selected store, and that an unbound kind reports rather than
// fabricates a command. The guard publishes into the store the command read,
// never the default its own working directory would resolve.
func TestReacquireCommand(t *testing.T) {
	t.Parallel()
	guard := ModelValidation{Kind: recipe.TaskInference, Validation: "guard", Location: "C:/models/qwen.gguf"}
	selected := filepath.Join("C:/stores/selected", "overgodb-store")
	name, args, env, err := cellCommand(guard, selected)
	if err != nil || name != "go" {
		t.Fatalf("guard command = (%q, %v)", name, err)
	}
	if !slices.Contains(args, "-guard") || !slices.Contains(args, "-publish") || args[len(args)-1] != "C:/models/qwen.gguf" {
		t.Fatalf("guard args = %v", args)
	}
	if slices.Contains(args, "-repo") {
		t.Fatalf("guard args = %v, must not pass retired -repo flag", args)
	}
	if wantEnv := dataroot.Env + "=" + filepath.Dir(selected); !slices.Contains(env, wantEnv) {
		t.Fatalf("guard env = %v, want %s", env, wantEnv)
	}

	if _, _, err := reacquireCommand(ModelValidation{Kind: recipe.TaskInference, Validation: "guard"}, selected); err == nil {
		t.Fatal("guard without a location bound a command")
	}
	if _, _, err := reacquireCommand(ModelValidation{Kind: recipe.TaskImageGen, Validation: "image-proof"}, selected); err == nil {
		t.Fatal("an image proof without a registered directory bound a command")
	}
}

// TestDNAGuardBindsTheSmokeLane holds a DNA model's guard cell to its owner:
// the cell runs every cycle, and -run binds validate -smoke on that model
// into the selected store, never the text guard and never no command at all.
func TestDNAGuardBindsTheSmokeLane(t *testing.T) {
	t.Parallel()
	store := filepath.Join("C:/stores/selected", "overgodb-store")
	carbon := testutil.ArtifactID(t, artifact.KindModel, "carbon")
	cell := ModelValidation{
		Model: carbon, ModelName: "Carbon", Location: "C:/models/carbon.gguf",
		Kind: recipe.TaskInference, Modality: dnaModality, Validation: guardValidation,
		Recipe: testutil.ArtifactID(t, artifact.KindRecipe, "carbon-inference"),
	}
	plan := SelectValidation(Inputs{Registered: []ModelValidation{cell}})
	if len(plan.Run) != 1 || plan.Run[0].Model != carbon {
		t.Fatalf("a DNA guard did not run every cycle: run=%+v", plan.Run)
	}
	name, args, env, err := cellCommand(plan.Run[0].ModelValidation, store)
	want := []string{"run", "./cmd/validate", "-smoke", "-model", carbon.String()}
	if err != nil || name != "go" || !slices.Equal(args, want) || !slices.Contains(env, dataroot.Env+"="+filepath.Dir(store)) {
		t.Fatalf("a DNA cell bound (%q, %v, %v, %v), want go %v with %s", name, args, env, err, want, dataroot.Env)
	}
}

// TestRunBindsMediaMeasurement holds each media and specialized validation
// to one measurement of the model through its active capability, into the
// selected store, so the loop's empty-plan run fills those models' scorecard
// rows in the store it read. Each cell is built as the cycle builds it, from
// a store holding the model as its registration recorded it, where the
// catalog locates the model by one weights file: a shard, the root weights,
// or a head's weights beneath the directory. The capability resolves the
// directory its registration inventoried, or, for a composite inventoried
// at a parent it shares, its own directory recorded inside that parent, so
// the command's path must re-inventory to the registered model the
// activation names and, for a generation model, select its registered
// source profile from the configuration beside its weights. An inference
// model's serving cell measures the weights file it serves.
func TestRunBindsMediaMeasurement(t *testing.T) {
	t.Parallel()
	roots, store := overgodbtest.DataRoot(t)
	ctx, models := t.Context(), roots.Models
	const selected = "C:/stores/selected"
	write := func(path, text string) {
		t.Helper()
		err := os.MkdirAll(filepath.Dir(path), 0o755)
		switch {
		case err != nil:
		case strings.HasSuffix(path, ".safetensors"):
			err = safetensors.Save(path, map[string][]float32{text: {1}}, map[string][]int{text: {1}}, nil)
		default:
			err = os.WriteFile(path, []byte(text), 0o600)
		}
		testcheck.NoError(t, err)
	}
	// The inventories the capabilities resolve: a Hugging Face repository,
	// a root configuration beside one weights file, one subdirectory per
	// tabular head, and an edit composite rooted at the parent it shares
	// with the base model beside it, which records its own directory there.
	composite := func(path string) (modelartifact.Inventory, error) {
		base := filepath.Join(filepath.Dir(path), "Wan2.1-T2V-1.3B")
		inventory, err := modelartifact.FromFiles(t.Context(), filepath.Dir(path), []modelartifact.FileSpec{
			{Path: filepath.Join(path, "model.safetensors"), Name: "liveedit/weights", Role: artifact.ComponentWeights},
			{Path: filepath.Join(base, "config.json"), Name: "wan/config", Role: artifact.ComponentConfig},
			{Path: filepath.Join(base, "model.safetensors"), Name: "wan/weights", Role: artifact.ComponentWeights},
		}, nil)
		if err != nil {
			return inventory, err
		}
		own, err := artifact.CanonicalLocalLocation(inventory.Manifest.ID, artifact.LocationDirectory, path)
		inventory.Locations = append(inventory.Locations, own)
		return inventory, err
	}
	rootWeights := func(root string) (modelartifact.Inventory, error) {
		return modelartifact.FromFiles(t.Context(), root, []modelartifact.FileSpec{
			{Path: filepath.Join(root, "config.json"), Name: "config", Role: artifact.ComponentConfig},
			{Path: filepath.Join(root, "model.safetensors"), Name: "weights", Role: artifact.ComponentWeights},
		}, nil)
	}
	heads := func(root string) (modelartifact.Inventory, error) {
		var specs []modelartifact.FileSpec
		for _, head := range []string{"classification", "regression"} {
			specs = append(specs,
				modelartifact.FileSpec{Path: filepath.Join(root, head, "config.json"), Name: head + "/config", Role: artifact.ComponentConfig},
				modelartifact.FileSpec{Path: filepath.Join(root, head, "model.safetensors"), Name: head + "/weights", Role: artifact.ComponentWeights})
		}
		return modelartifact.FromFiles(t.Context(), root, specs, nil)
	}
	register := func(name string, inventory func(string) (modelartifact.Inventory, error), files map[string]string) artifact.ID {
		t.Helper()
		root := filepath.Join(models, name)
		for path, text := range files {
			write(filepath.Join(root, filepath.FromSlash(path)), text)
		}
		resolved := testcheck.Must(inventory(root))(t)
		batch, err := resolved.Batch("fixture/model/" + name)
		if err == nil {
			err = modelrecipe.PublishFacts(ctx, store, batch)
		}
		testcheck.NoError(t, err)
		return resolved.Manifest.ID
	}
	activate := func(definition recipe.Definition, err error) {
		t.Helper()
		if err == nil {
			err = modelrecipetest.PublishActivation(ctx, store, "fixture/activation/"+definition.ID.String(), definition)
		}
		testcheck.NoError(t, err)
	}
	sharded := register("SenseNova", modelartifact.FromHFPath, map[string]string{
		"config.json":                      `{"model_type":"neo_chat","architectures":["NEOChatModel"]}`,
		"model-00001-of-00002.safetensors": "first",
		"model-00002-of-00002.safetensors": "second",
		"model.safetensors.index.json":     `{"metadata":{},"weight_map":{"first":"model-00001-of-00002.safetensors","second":"model-00002-of-00002.safetensors"}}`,
	})
	single := register("Un-0", rootWeights, map[string]string{"config.json": `{"model_type":"un0"}`, "model.safetensors": "weights"})
	headed := register("tabfm", heads, map[string]string{
		"config.json": `{}`, "classification/config.json": `{}`, "classification/model.safetensors": "classification",
		"regression/config.json": `{}`, "regression/model.safetensors": "regression",
	})
	repository := register("needle", modelartifact.FromHFPath, map[string]string{"config.json": `{"model_type":"t5"}`, "model.safetensors": "needle"})
	thoughts := register("Fractale", rootWeights, map[string]string{"config.json": `{"model_type":"thought-bank"}`, "model.safetensors": "bank"})
	edit := register("LiveEdit", composite, map[string]string{
		"model.safetensors": "edit", "../Wan2.1-T2V-1.3B/config.json": `{}`, "../Wan2.1-T2V-1.3B/model.safetensors": "base",
	})
	flow := testutil.ArtifactID(t, artifact.KindProfile, "flow profile")
	testutil.PublishArtifact(t, store, flow)
	activate(modelrecipe.ReferenceVideoEditDefinition(edit, flow))
	activate(modelrecipe.GenerationDefinition(modelrecipe.ModuleRoutedImagePrepare, sharded, flow))
	activate(modelrecipe.GenerationDefinition(modelrecipe.ModuleOscillatorImagePrepare, single, artifact.ID{}))
	activate(modelrecipe.GenerationDefinition(modelrecipe.ModuleOscillatorVideoPrepare, single, artifact.ID{}))
	activate(modelrecipe.CapabilityDefinition(recipe.TaskTabular, headed))
	activate(modelrecipe.CapabilityDefinition(recipe.TaskSeq2Seq, repository))
	activate(modelrecipe.CapabilityDefinition(recipe.TaskGeneration, thoughts))

	cells := testcheck.Must(registeredCells(ctx, store))(t)
	for _, want := range []struct {
		model      artifact.ID
		task       recipe.Task
		validation string
		inventory  func(string) (modelartifact.Inventory, error)
		prepare    recipe.ModuleID
	}{
		{sharded, recipe.TaskImageGen, "image-proof", modelartifact.FromHFPath, modelrecipe.ModuleRoutedImagePrepare},
		{single, recipe.TaskImageGen, "image-proof", rootWeights, modelrecipe.ModuleOscillatorImagePrepare},
		{single, recipe.TaskVideoGen, "video-proof", rootWeights, modelrecipe.ModuleOscillatorVideoPrepare},
		{headed, recipe.TaskTabular, "specialized-proof", heads, ""},
		{repository, recipe.TaskSeq2Seq, "specialized-proof", modelartifact.FromHFPath, ""},
		{thoughts, recipe.TaskGeneration, "specialized-proof", rootWeights, ""},
		{edit, recipe.TaskVideoGen, "video-proof", composite, ""},
	} {
		at := slices.IndexFunc(cells, func(cell ModelValidation) bool { return cell.Model == want.model && cell.Kind == want.task })
		if at < 0 || cells[at].Validation != want.validation {
			t.Fatalf("no %s cell for the %s activation of %s: %+v", want.validation, want.task, want.model, cells)
		}
		cell := cells[at]
		if info, err := os.Stat(cell.Location); err != nil || info.IsDir() {
			t.Fatalf("the catalog locates %s at %q, not by one of its weights files (%v)", want.model, cell.Location, err)
		}
		name, args, err := reacquireCommand(cell, selected)
		prefix := []string{"run", "./cmd/recipe", "measure", "-task", string(want.task)}
		if err != nil || name != "go" || len(args) != len(prefix)+1 || !slices.Equal(args[:len(prefix)], prefix) {
			t.Fatalf("%s %s bound (%q, %v, %v), want go %v <model>", want.task, want.validation, name, args, err, prefix)
		}
		path := args[len(args)-1]
		if resolved, err := want.inventory(path); err != nil || resolved.Manifest.ID != want.model {
			t.Errorf("%s %s measures %s, which re-inventories to %s (%v), not the registered model %s located at %s",
				want.task, want.validation, path, resolved.Manifest.ID, err, want.model, cell.Location)
		}
		if want.prepare == "" {
			continue
		}
		identity, err := hfrepo.InspectIdentity(path)
		profile, profileErr := modelrecipe.ResolveGenerationSource(want.task, identity)
		if err != nil || profileErr != nil || profile.Prepare != want.prepare {
			t.Errorf("%s %s measures %s, which selects source profile %q (%v), want %q",
				want.task, want.validation, path, profile.Prepare, errors.Join(err, profileErr), want.prepare)
		}
	}

	serving := ModelValidation{Kind: recipe.TaskInference, Validation: servingValidation, Location: "C:/models/qwen.gguf"}
	name, args, err := reacquireCommand(serving, selected)
	if want := []string{"run", "./cmd/recipe", "measure", "-task", string(recipe.TaskInference), serving.Location}; err != nil || name != "go" || !slices.Equal(args, want) {
		t.Fatalf("serving measurement bound (%q, %v, %v), want go %v", name, args, err, want)
	}
}

// TestValidateRunEmpty proves an empty run set, such as -run -background with
// no background cell, is a clean no-op: no command executes.
func TestValidateRunEmpty(t *testing.T) {
	t.Parallel()
	var out bytes.Buffer
	plan := Plan{OperatorOwned: []Selected{{}, {}}}
	if err := executeRun(t.Context(), &out, ".", "C:/stores/selected", nil, plan, scopeCycle); err != nil {
		t.Fatalf("empty run set errored: %v", err)
	}
	if !strings.Contains(out.String(), "nothing to re-acquire") {
		t.Fatalf("empty run output = %q", out.String())
	}
}

// TestValidateRunCycleLanes runs each cycle lane's tests one at a time, each acquired only by the outcomes it requires,
// read from its own run's events: its package completes with its test passing, a declared exclusion beside them visible
// but uncredited. A package that cannot be read, and a zero-exit skip that a same-named test passing in another package
// does not excuse, each withhold by name; a lane whose tests only declared themselves inapplicable acquires nothing, is
// said, and fails nothing (SQA-673).
func TestValidateRunCycleLanes(t *testing.T) {
	t.Parallel()
	const fixtures = "./testdata/"
	repo := laneModule(t, fixtures)
	var out bytes.Buffer
	passingPlan := Plan{Suites: []landing.CycleLane{
		{Name: "tested", Command: []string{"test"}, Packages: []string{fixtures + "probefixture"}},
		{Name: "inapplicable", Command: []string{"test"}, TestPrefix: "TestElsewhere", Packages: []string{fixtures + "probefixture"}},
	}}
	if err := executeRun(t.Context(), &out, repo, "C:/stores/selected", nil, passingPlan, scopeCycle); err != nil {
		t.Fatalf("a run whose one failing-free lane declared itself inapplicable failed: %v\n%s", err, out.String())
	}
	if said := out.String(); !strings.Contains(said, "cycle lane inapplicable declared inapplicable here") || !strings.Contains(said, "TestElsewhere") {
		t.Errorf("a lane whose required test declared itself inapplicable is not said apart: %s", said)
	}
	if !strings.Contains(out.String(), "re-acquired 1 cell(s)") {
		t.Errorf("cycle lanes run said %s, want the tested lane acquired", out.String())
	}
	// Each failing lane mode stops fail-fast with its own refusal message (SQA-618).
	for _, tc := range []struct {
		lane landing.CycleLane
		want string
	}{
		{landing.CycleLane{Name: "failed", Command: []string{"test"}, Packages: []string{"./no-such-package"}}, "./no-such-package failed"},
		{landing.CycleLane{Name: "skipped", Command: []string{"test"}, TestPrefix: "TestUnavailableCapability", Packages: []string{fixtures + "probefixture", fixtures + "skipfixture"}},
			"testdata/skipfixture: TestUnavailableCapability skipped"},
	} {
		var failOut bytes.Buffer
		failErr := executeRun(t.Context(), &failOut, repo, "C:/stores/selected", nil, Plan{Suites: []landing.CycleLane{tc.lane}}, scopeCycle)
		if failErr == nil || !strings.Contains(failErr.Error(), "cycle lane "+tc.lane.Name+": ") || !strings.Contains(failErr.Error(), tc.want) {
			t.Errorf("cycle lane %s is not withheld as a failure saying %q: %v", tc.lane.Name, tc.want, failErr)
		}
	}
}

// laneModule is a module of its own holding the cycle lanes' fixture packages under fixtures: probefixture, whose
// TestExisting and TestUnavailableCapability pass and whose TestElsewhere declares itself inapplicable as
// testskip.NotApplicable declares it, and skipfixture, whose TestUnavailableCapability skips. The lanes run there: run
// on this checkout, go test kept the package's pass under the identity of the whole tree, which every commit changes
// (SQA-721).
func laneModule(t *testing.T, fixtures string) string {
	t.Helper()
	root := t.TempDir()
	testcheck.WriteTextFile(t, root, "go.mod", "module fixture\n\ngo 1.26\n")
	testcheck.WriteTextFile(t, root, path.Join(fixtures, "probefixture", "probe_test.go"), "package probefixture\n\nimport \"testing\"\n\n"+
		"func TestExisting(t *testing.T) {}\n\nfunc TestUnavailableCapability(t *testing.T) {}\n\n"+
		fmt.Sprintf("func TestElsewhere(t *testing.T) {\n\tt.Attr(%q, %q)\n\tt.Skip(%q)\n}\n", testskip.Key, testskip.KindInapplicable, testskip.Inapplicable+": a fixture of another lane"))
	testcheck.WriteTextFile(t, root, path.Join(fixtures, "skipfixture", "skip_test.go"), "package skipfixture\n\nimport \"testing\"\n\n"+
		"func TestUnavailableCapability(t *testing.T) {\n\tt.Skip(\"fixture unavailable\")\n}\n")
	return root
}

// TestValidateRunUnbound proves an unbound cell is reported as incomplete
// coverage without executing anything, never silently skipped.
func TestValidateRunUnbound(t *testing.T) {
	t.Parallel()
	var out bytes.Buffer
	model := testutil.ArtifactID(t, artifact.KindModel, "wan")
	plan := Plan{Run: []Selected{{ModelValidation: ModelValidation{Model: model, ModelName: "Wan", Kind: recipe.TaskVideoGen, Validation: "video-proof"}}}}
	// A cells-only phase has no lane order and needs no module graph.
	err := executeRun(t.Context(), &out, t.TempDir(), "C:/stores/selected", nil, plan, scopeCells)
	if strings.Contains(out.String(), "the lanes order by") {
		t.Fatal("cell looked for a lane graph", out.String())
	}
	if err == nil || !strings.Contains(err.Error(), "no bound command") {
		t.Fatalf("unbound run = %v", err)
	}
}

// TestOnlyACommandStartedWithGoRunIsLinkedWithIdentities holds what a cell's
// command is given of this command's own execution identities: a go run is
// linked with them, ahead of what it runs and with its arguments kept; a go
// test, a tool that is not the Go tool and a command with no arguments are
// left as they are; and a command that holds no identities passes none on.
func TestOnlyACommandStartedWithGoRunIsLinkedWithIdentities(t *testing.T) {
	t.Parallel()
	const linked = "-X=overgo/internal/inferencesurface.stamp=overgo/internal/latentvideo=abc"
	measure := []string{"run", "./cmd/recipe", "measure", "-task", "video-gen"}
	if got, want := linkedRun("go", measure, linked), []string{"run", "-ldflags=" + linked, "./cmd/recipe", "measure", "-task", "video-gen"}; !slices.Equal(got, want) || len(measure) != len(want)-1 {
		t.Fatalf("a go run is started with %v; want %v, and the cell's own arguments untouched", got, want)
	}
	for _, kept := range []struct {
		name   string
		args   []string
		linked string
	}{
		{"go", []string{"test", "./internal/cuda/...", "-count=1"}, linked},
		{"nvidia-smi", []string{"run"}, linked},
		{"go", nil, linked},
		{"go", measure, ""},
	} {
		if got := linkedRun(kept.name, kept.args, kept.linked); !slices.Equal(got, kept.args) {
			t.Errorf("%s %v with the flag %q is started with %v; want it left as it is", kept.name, kept.args, kept.linked, got)
		}
	}
}

// TestExecuteMeasuredPreservesLiveScratchEntries holds executeMeasured to
// sweeping only abandoned scratch folders so a background validate -run never
// deletes a concurrent test's live private data root under OVERGO_DATA_ROOT/scratch.
func TestExecuteMeasuredPreservesLiveScratchEntries(t *testing.T) {
	t.Parallel()
	roots, store := overgodbtest.DataRoot(t)
	scratch := roots.Scratch()
	livePID := filepath.Join(scratch, fmt.Sprintf("pid-%d-live", os.Getpid()))
	deadPID := filepath.Join(scratch, "pid-1073741824-dead")
	unprefixed := filepath.Join(scratch, "other-entry")
	for _, dir := range []string{livePID, deadPID, unprefixed} {
		testcheck.NoError(t, os.MkdirAll(dir, 0o700))
		testcheck.NoError(t, os.WriteFile(filepath.Join(dir, "marker"), []byte("x"), 0o600))
	}

	noopMeasure := func(_ context.Context, _ io.Writer, run func() error) (landing.Reading, error) {
		return landing.Reading{}, run()
	}
	testcheck.NoError(t, executeMeasured(t.Context(), io.Discard, t.TempDir(), roots.Store, store, Plan{}, scopeLanes, noopMeasure))

	for _, keep := range []string{livePID, unprefixed} {
		if _, err := os.Stat(keep); err != nil {
			t.Errorf("live scratch entry %s was removed by executeMeasured: %v", keep, err)
		}
	}
	if _, err := os.Stat(deadPID); !errors.Is(err, os.ErrNotExist) {
		t.Errorf("dead pid scratch entry %s survived executeMeasured: err=%v", deadPID, err)
	}
}

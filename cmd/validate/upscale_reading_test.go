package main

import (
	"bytes"
	"encoding/json"
	"os"
	"path"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"overgo/internal/cuda/nvvfx"
	"overgo/internal/dataroot"
	"overgo/internal/jsonfile"
	"overgo/internal/latentvideo"
	"overgo/internal/media"
	"overgo/internal/overgodb"
	"overgo/internal/plan"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
	"overgo/internal/scorecard"
	"overgo/internal/testcheck"
)

// TestTheUpscaleReadingIsACell holds the reading of RTX Video Super Resolution's levels to a cycle cell
// (measurements-leave-tests/upscale-cell): a machine holding no Video Effects runtime has none; one that holds it has
// one cell, of no model, on the task whose clips it finishes, that the scorecard waits on, whose command is evaluate's
// reading into the store's data root, and which is due while the data root keeps no reading. The reading it writes, in
// the data root beside the runtime's record, is the one the default level is read from. A run selected by what changed
// leaves it standing where nothing reaches it and its reading was read on this runtime and machine, and measures it
// where its reading names another machine or another runtime, which keys its credit too, or where a change reaches the
// code it runs (the runtime's loader).
func TestTheUpscaleReadingIsACell(t *testing.T) {
	// Serial: it names the data root the default level is read from and empties the setting NVIDIA's installer writes.
	t.Setenv("NV_VIDEO_EFFECTS_PATH", "")
	roots := dataroot.ForBase(t.TempDir())
	base := filepath.Dir(roots.Store)
	testcheck.NoError(t, testcheck.Must(overgodb.Create(roots.Store))(t).Close())
	t.Setenv(dataroot.Env, base)

	// A module whose evaluate, the command the reading runs, links the packages the reading runs, each a file alone,
	// committed.
	repository, _ := fixtureRepository(t)
	git := func(args ...string) string {
		return runTestGit(t, repository, append([]string{"-c", "user.name=fixture", "-c", "user.email=fixture@example.com"}, args...)...)
	}
	commit := func(message string) string {
		git("add", "-A")
		git("commit", "-q", "-m", message)
		return git("rev-parse", "HEAD")
	}
	testcheck.WriteTextFile(t, repository, "go.mod", "module overgo\n\ngo 1.26\n")
	linked := []string{"internal/latentvideo", "internal/cuda/nvvfx", "internal/cuda/device", "internal/media"}
	imports := ""
	for _, directory := range linked {
		testcheck.WriteTextFile(t, repository, directory+"/doc.go", "package "+path.Base(directory)+"\n")
		imports += "import _ \"overgo/" + directory + "\"\n"
	}
	testcheck.WriteTextFile(t, repository, "cmd/evaluate/main.go", "package main\n\n"+imports+"\nfunc main() {}\n")
	// The committed data a dry run's projection grounding reads.
	testcheck.WriteTextFile(t, repository, protocolOracle, "fixture\n")
	testcheck.WriteTextFile(t, repository, e4bProtocol, "fixture\n")
	for _, suite := range projectionSuites {
		testcheck.WriteTextFile(t, repository, suite, "{}\n")
	}
	recorded := commit("the fixture's packages")

	// planned is validate's dry run of the upscale reading's cells on the fixture, its refusal where it plans none.
	planned := func(args ...string) (Plan, error) {
		var output bytes.Buffer
		if err := runArgsIn(t.Context(), roots, append([]string{"-root", repository, "-validation", "upscale-reading"}, args...), &output); err != nil {
			return Plan{}, err
		}
		var decoded Plan
		testcheck.NoError(t, json.Unmarshal(output.Bytes(), &decoded))
		return decoded, nil
	}
	// due is the one cell a plan measures, failing the test where it measures none or more.
	due := func(args ...string) Selected {
		t.Helper()
		selected := testcheck.Must(planned(args...))(t)
		if len(selected.Run) != 1 || len(selected.Background) != 0 {
			t.Fatalf("validate %v plans %+v and %+v, want the upscale reading's one cell, which the scorecard waits on", args, selected.Run, selected.Background)
		}
		return selected.Run[0]
	}
	// standing says the plan, selected by what changed, leaves the cell's last reading standing.
	standing := func() {
		t.Helper()
		if selected, err := planned("-reached"); err == nil || !strings.Contains(err.Error(), "no cell of the plan has those validations") {
			t.Fatalf("a run no change reaches measures %+v (%v), want the reading standing", selected.Run, err)
		}
	}

	if _, err := planned(); err == nil || !strings.Contains(err.Error(), "no cell of the plan has those validations") {
		t.Fatalf("a machine without NVIDIA's Video Effects runtime plans the upscale reading (%v)", err)
	}
	effects := t.TempDir()
	for _, file := range nvvfx.Files() {
		testcheck.WriteTextFile(t, effects, file, "library\n")
	}
	testcheck.Must(media.RecordClipRuntimes(media.ClipRuntimes{Effects: effects}, nvvfx.Files()))(t)

	cell := due()
	if cell.Model.Valid() || cell.Kind != recipe.TaskVideoGen || cell.Consumed == "" || cellKey(cell.ModelValidation) == "" || !strings.Contains(cell.Reason, "keeps no upscale reading") || !strings.HasPrefix(cell.Promotion, "blocking: ") {
		t.Fatalf("the upscale reading's cell is %+v; want one of no model on %s, keyed for its credit by the runtime, due for the reading the data root does not keep, the scorecard waiting on it", cell, recipe.TaskVideoGen)
	}
	name, args, environment, err := cellCommand(cell.ModelValidation, roots.Store)
	if err != nil || name != "go" || !slices.Equal(args, []string{"run", "./cmd/evaluate", "-read-upscale-levels"}) || !slices.Contains(environment, dataroot.Env+"="+base) {
		t.Fatalf("the upscale reading runs %s %v under %v (%v), want go run ./cmd/evaluate -read-upscale-levels into the store's data root", name, args, environment, err)
	}

	// The reading the command writes, read on this runtime and machine: the default level is its best.
	read := func(runtime, machine string) {
		t.Helper()
		testcheck.NoError(t, jsonfile.Write(filepath.Join(base, "upscale-reading.json"), map[string]any{
			"read": "2026-12-10", "source": "the fixture", "runtime": runtime, "machine": machine,
			"levels": []map[string]any{
				{"level": "clean-high", "factor": 2, "clips": 1, "vmaf": 98}, {"level": "clean-high", "factor": 4, "clips": 1, "vmaf": 80},
				{"level": "high", "factor": 2, "clips": 1, "vmaf": 99}, {"level": "high", "factor": 4, "clips": 1, "vmaf": 86},
			},
		}, 0o600))
	}
	read(cell.Consumed, plan.MachineIdentity())
	if level := latentvideo.UpscaleLevel("").Default(); level != "high" {
		t.Fatalf("with the data root's reading scoring high best, a request naming no level runs at %q", level)
	}
	if cell := due(); !strings.Contains(cell.Reason, "re-acquired every cycle") {
		t.Fatalf("a run not selected by what changed plans the reading as %q, want it measured as every cell is", cell.Reason)
	}

	// Selected by what changed since the scorecard's commit: an unrelated change leaves the reading standing.
	publish := func(at time.Time, revision string, reading Selected) {
		t.Helper()
		record := commandRecord(t, revision, roots.Store, []ModelValidation{reading.ModelValidation})
		record.Machine = testcheck.Must(runrecord.ThisMachine())(t)
		testcheck.Must(scorecard.Publish(scorecard.Directory(roots.Store), at, *record))(t)
	}
	published := time.Now().Add(-time.Minute)
	publish(published, recorded, cell)
	testcheck.WriteTextFile(t, repository, "notes.md", "an unrelated change\n")
	next := commit("an unrelated change")
	standing()
	read(cell.Consumed, "another machine")
	if cell := due("-reached"); !strings.Contains(cell.Reason, "another machine") {
		t.Fatalf("a reading of another machine is planned as %q, want it read again for the machine", cell.Reason)
	}
	read(cell.Consumed, plan.MachineIdentity())
	standing()

	// Another runtime: its libraries changed, the reading is read again and its credit is kept under the new runtime.
	testcheck.NoError(t, os.WriteFile(filepath.Join(effects, nvvfx.Files()[0]), []byte("another build of the library\n"), 0o600))
	moved := due("-reached")
	if !strings.Contains(moved.Reason, "another Video Effects runtime") || moved.Consumed == cell.Consumed || cellKey(moved.ModelValidation) == cellKey(cell.ModelValidation) {
		t.Fatalf("after the runtime changed the reading is planned as %q, consuming %q where it consumed %q; want it read again, keyed by the new runtime", moved.Reason, moved.Consumed, cell.Consumed)
	}
	read(moved.Consumed, plan.MachineIdentity())
	// The file alone cannot bind the scorecard to the replacement runtime.
	due("-reached")
	publish(published.Add(time.Second), next, moved)
	testcheck.WriteTextFile(t, repository, "notes.md", "another unrelated change\n")
	commit("leave the new reading standing")
	standing()

	// A change to the code it runs reaches it: the runtime's loader.
	testcheck.WriteTextFile(t, repository, "internal/cuda/nvvfx/doc.go", "package nvvfx\n\n// Changed.\n")
	commit("the runtime's loader changed")
	if cell := due("-reached"); cell.Validation != "upscale-reading" {
		t.Fatalf("a change to the runtime's loader plans %+v, want the upscale reading", cell)
	}
}

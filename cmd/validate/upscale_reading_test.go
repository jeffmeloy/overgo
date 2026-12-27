package main

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"overgo/internal/cuda/nvvfx"
	"overgo/internal/dataroot"
	"overgo/internal/jsonfile"
	"overgo/internal/latentvideo"
	"overgo/internal/media"
	"overgo/internal/overgodb"
	"overgo/internal/plan"
	"overgo/internal/recipe"
	"overgo/internal/testcheck"
)

// The optional upscale measurement supplies a real default and
// identifies the effects runtime. Closing timings never launch it.
func TestTheUpscaleReadingIsACell(t *testing.T) {
	// Serial: it names the data root the default level is read from and empties the setting NVIDIA's installer writes.
	t.Setenv("NV_VIDEO_EFFECTS_PATH", "")
	roots := dataroot.ForBase(t.TempDir())
	base := filepath.Dir(roots.Store)
	testcheck.NoError(t, testcheck.Must(overgodb.Create(roots.Store))(t).Close())
	t.Setenv(dataroot.Env, base)

	repository, _ := fixtureRepository(t)
	// The committed data a dry run's projection grounding reads.
	testcheck.WriteTextFile(t, repository, protocolOracle, "fixture\n")
	testcheck.WriteTextFile(t, repository, e4bProtocol, "fixture\n")
	for _, suite := range projectionSuites {
		testcheck.WriteTextFile(t, repository, suite, "{}\n")
	}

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
	reading, found, err := latentvideo.ReadUpscaleReading(roots)
	if err != nil || !found {
		t.Fatalf("missing calibration: %v", err)
	}
	reading.Levels[1] = reading.Levels[0]
	testcheck.NoError(t, jsonfile.Write(latentvideo.UpscaleReadingPath(roots), reading, 0o600))
	if invalid := due("-reached"); !strings.Contains(invalid.Reason, "repeated reading") {
		t.Fatalf("duplicate measurement retained credit: %+v", invalid)
	}
	read(cell.Consumed, plan.MachineIdentity())
	var out bytes.Buffer
	testcheck.NoError(t, runArgsIn(t.Context(), roots, []string{"-root", repository, "-reached"}, &out))
	var closing Plan
	testcheck.NoError(t, json.Unmarshal(out.Bytes(), &closing))
	if len(closing.Run) != 0 {
		t.Fatalf("close scheduled %d checks for the optional upscale reading", len(closing.Run))
	}

	read(cell.Consumed, "another machine")
	if cell := due("-reached"); !strings.Contains(cell.Reason, "another machine") {
		t.Fatalf("a reading of another machine is planned as %q, want it read again for the machine", cell.Reason)
	}
	read(cell.Consumed, plan.MachineIdentity())

	// Another runtime: its libraries changed, the reading is read again and its credit is kept under the new runtime.
	testcheck.NoError(t, os.WriteFile(filepath.Join(effects, nvvfx.Files()[0]), []byte("another build of the library\n"), 0o600))
	moved := due("-reached")
	if !strings.Contains(moved.Reason, "another Video Effects runtime") || moved.Consumed == cell.Consumed || cellKey(moved.ModelValidation) == cellKey(cell.ModelValidation) {
		t.Fatalf("after the runtime changed the reading is planned as %q, consuming %q where it consumed %q; want it read again, keyed by the new runtime", moved.Reason, moved.Consumed, cell.Consumed)
	}
}

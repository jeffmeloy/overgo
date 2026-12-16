package main

import (
	"bytes"
	"flag"
	"io"
	"os"
	"path/filepath"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/composition"
	"overgo/internal/dataroot"
	"overgo/internal/evaluation"
	"overgo/internal/jsonfile"
	"overgo/internal/overgodbtest"
	"overgo/internal/runrecord"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// TestBridgeReplayRequiresTheFrozenDevelopmentPanel replays an offline
// study through the command. The native receipt pays for exactly one pass.
func TestBridgeReplayRequiresTheFrozenDevelopmentPanel(t *testing.T) {
	dir := t.TempDir()
	roots, _ := overgodbtest.DataRoot(t)
	t.Setenv(dataroot.Env, filepath.Dir(roots.Store))
	flags, args := flag.CommandLine, os.Args
	t.Cleanup(func() { flag.CommandLine, os.Args = flags, args })
	var inputs evaluation.ControlSliceInputs
	testcheck.NoError(t, jsonfile.DecodeStrict("../../internal/evaluation/testdata/control_slice.json", &inputs))
	slice := testcheck.Must(evaluation.FreezeControlSlice(inputs))(t)
	declaration := slice.Declaration
	pass := testcheck.Must(runrecord.NewResourceFitness(runrecord.ResourceFitness{
		Scope:    runrecord.ResourceScope{Surface: runrecord.SurfaceEvaluation, Workload: declaration.ID, Attempt: testutil.ArtifactID(t, artifact.KindRun, "pass")},
		Measures: []runrecord.ResourceMeasure{{Metric: runrecord.ResourceGPUNS, Value: 10}, {Metric: runrecord.ResourceWallNS, Value: 12}},
	}))(t)
	candidate := testutil.ArtifactID(t, artifact.KindModel, "ridge")
	var sealed artifact.ID
	var requests []artifact.ID
	for _, family := range declaration.Families {
		if family.View == composition.DevelopmentView.View() {
			requests = append(requests, family.Cases...)
		} else {
			sealed = family.Cases[0]
		}
	}
	var arms []map[string]any
	for i, id := range []artifact.ID{inputs.Native.Model, inputs.Control.Model, candidate} {
		var draws []map[string]any
		for _, request := range requests {
			for _, seed := range []int{0, 13} {
				draws = append(draws, map[string]any{"request": request, "seed": seed, "right": i > 0, "fallback": false, "first_ns": 100, "peak_bytes": 1024})
			}
		}
		name := inputs.Protocol.Pool[i]
		arms = append(arms, map[string]any{"name": name, "model": id, "receipt": testutil.ArtifactID(t, artifact.KindEvidence, name), "draws": draws})
	}
	data := map[string]any{"arms": arms, "seeds": [][]int{{0}, {13}}, "targets": []int{1, 1, 1}}
	spec := map[string]any{"slice": inputs, "pass": pass, "replay": data}
	path, out := filepath.Join(dir, "study.json"), filepath.Join(dir, "report.json")
	check := func(valid bool) []byte {
		t.Helper()
		testcheck.NoError(t, jsonfile.Write(path, spec, 0600))
		flag.CommandLine = flag.NewFlagSet("evaluate", flag.ContinueOnError)
		flag.CommandLine.SetOutput(io.Discard)
		os.Args = []string{"evaluate", "-replay-bridges", path, "-suite-out", out}
		err := run()
		if !valid {
			if err == nil {
				t.Fatal("accepted changed study")
			}
			if _, err := os.Stat(out); !os.IsNotExist(err) {
				t.Fatal("wrote a report for a refused study")
			}
			return nil
		}
		testcheck.NoError(t, err)
		var got struct {
			Slice, Input artifact.ID
			Selection    struct{ Selected struct{ Right int } }
			Next         struct{ Model artifact.ID }
		}
		testcheck.NoError(t, jsonfile.Decode(out, &got))
		if got.Slice != declaration.ID || got.Input.Kind() != artifact.KindEvidence || got.Selection.Selected.Right != len(requests)*2 || got.Next.Model != candidate {
			t.Fatalf("unexpected bridge result %+v", got)
		}
		result := testcheck.Must(os.ReadFile(out))(t)
		testcheck.NoError(t, os.Remove(out))
		return result
	}
	if !bytes.Equal(check(true), check(true)) {
		t.Fatal("development replay changed")
	}
	draws := arms[2]["draws"].([]map[string]any)
	delete(draws[0], "seed")
	check(false)
	draws[0]["seed"] = 13
	check(false)
	draws[0]["seed"] = 0
	draws[0]["request"] = sealed
	check(false)
	draws[0]["request"] = requests[0]
	delete(draws[0], "right")
	check(false)
	draws[0]["right"] = true
	arms[2]["draws"] = draws[:len(draws)-1]
	check(false)
	arms[2]["draws"] = draws
	data["seeds"] = [][]int{{0}, {0}}
	check(false)
	data["seeds"] = [][]int{{0}, {13}}
	id := testutil.ArtifactID(t, artifact.KindEvidence, "failed capture")
	data["order"] = []artifact.ID{id}
	check(false)
	failed := map[string]any{"id": id, "model": candidate, "gpu_ns": 1, "view": "development", "failure": "capture failed"}
	data["attempts"] = []any{failed}
	check(false)
	failed["level"] = 0
	failed["correct"] = []int{1}
	check(false)
	delete(failed, "correct")
	failed["gpu_ns"] = 11
	check(false)
	delete(data, "order")
	delete(data, "attempts")
	pass.Scope.Workload = testutil.ArtifactID(t, artifact.KindEvidence, "foreign")
	spec["pass"] = pass
	check(false)
}

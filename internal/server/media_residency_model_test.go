//go:build modeltest

package server

import (
	"context"
	"path/filepath"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/capabilityruntime"
	"overgo/internal/cuda/device"
	"overgo/internal/cuda/driver"
	"overgo/internal/dataroot"
	"overgo/internal/devicestats"
	"overgo/internal/mediacapability"
	"overgo/internal/modelrecipe"
	"overgo/internal/operation"
	"overgo/internal/recipe"
	"overgo/internal/servingtest/activated"
	"overgo/internal/tensorstats"
	"overgo/internal/testcheck"
)

func TestAlternatingMediaResidency(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	live := testcheck.Must(dataroot.Resolve())(t)
	_, store := activated.Root(t)
	worker := testcheck.Must(device.New(0))(t)
	defer func() { testcheck.NoError(t, worker.Close()) }()
	read := func(ctx context.Context) (devicestats.DeviceMemory, error) {
		var m devicestats.DeviceMemory
		err := worker.Do(ctx, func(state *device.State) error {
			var err error
			m.FreeBytes, m.TotalBytes, err = state.Driver.MemInfo()
			return err
		})
		return m, err
	}
	type workload struct {
		task           recipe.Task
		directory, raw string
		id             artifact.ID
		capability     WorkflowCapability
		output         artifact.ID
		peak           uint64
	}
	cases := []workload{
		{task: recipe.TaskImageGen, directory: "SimpleDiffusion-TensorProductAttentionRope", raw: `{"seed":7,"steps":8,"height":256,"width":256}`},
		{task: recipe.TaskSpeech, directory: "Drama-3-GGUF", raw: `{"seed":7,"text":"The lighthouse is ready.","max_frames":24}`},
	}
	catalog := BindGenerationCatalog(mediacapability.Catalog(), mediacapability.Controls, mediacapability.OutputContent)
	var measured capabilityruntime.Measured
	for i := range cases {
		w := &cases[i]
		w.id = activated.Capability(t, store, filepath.Join(live.Models, w.directory), w.task).ID
		execute := catalog.Execute[w.task]
		catalog.Execute[w.task] = func(ctx context.Context, store artifact.Repository, path string, selection modelrecipe.CapabilityEvidenceSelection, input string) (any, error) {
			out, err := execute(ctx, store, path, selection, input)
			measured, _ = out.(capabilityruntime.Measured)
			return out, err
		}
	}
	workspace := NewStoreGenerationWorkspace(store, catalog, 16)
	h := testcheck.Must(New(Config{Repository: store, Workflows: workspace}, &fakeGenerator{}))(t)
	defer func() { testcheck.NoError(t, h.Close()) }()
	h.host.deviceMemory = read
	caps := testcheck.Must(h.config.Workflows.WorkflowCapabilities(ctx, workflowGeneration))(t)
	for i := range cases {
		w := &cases[i]
		w.capability = testcheck.Must(selectWorkflowCapability(caps, w.task, w.id))(t)
	}
	clearIdle := func() { testcheck.Must(capabilityruntime.ReleaseIdleSessions(ctx))(t) }
	defer clearIdle()
	// The two arms use the same server and real executors. Force a
	// fresh operation for each call so no stored output counts as a hit.
	serve := func(w *workload, fit, cold bool) time.Duration {
		t.Helper()
		before := testcheck.Must(read(ctx))(t)
		base := driver.ProcessCurrentBytes()
		driver.ResetStagePeakBytes()
		measured = capabilityruntime.Measured{}
		run := func(ctx context.Context) (operation.Completion, error) {
			return h.config.Workflows.ExecuteWorkflow(ctx, workflowGeneration, w.capability, []byte(w.raw), testReporter{})
		}
		fresh := capabilityruntime.FreshRun(ctx)
		start := time.Now()
		var result operation.Completion
		if fit {
			result = testcheck.Must(h.runDeviceRun(fresh, workflowGeneration, w.capability, run))(t)
		} else {
			result = testcheck.Must(run(fresh))(t)
		}
		wall := time.Since(start)
		peak, retained := driver.StagePeakBytes(), driver.ProcessCurrentBytes()
		t.Logf("%s fit=%t wall=%s load=%s free=%d base=%d peak=%d retained=%d", w.task, fit, wall, measured.Load, before.FreeBytes, base, peak, retained)
		if len(result.Outputs) == 0 || len(measured.Phases) == 0 || (measured.Load > 0) != cold {
			t.Fatalf("expected fresh %s output, cold=%t", w.task, cold)
		}
		if w.output.Valid() && w.output != result.Outputs[0] {
			t.Fatalf("%s output changed from %s to %s", w.task, w.output, result.Outputs[0])
		}
		w.output = result.Outputs[0]
		if w.peak == 0 {
			after := testcheck.Must(read(ctx))(t)
			if peak <= base || before.FreeBytes <= after.FreeBytes {
				t.Fatal("missing load measurement")
			}
			w.peak = max(peak-base, before.FreeBytes-after.FreeBytes)
			need, fits, _ := residentFit(w.peak, before)
			if !fits {
				t.Fatal("measured load would not fit")
			}
			t.Logf("environment=%s device=%d recipe=%s request=%s output=%s need=%d", testcheck.Must(h.environment.Ran())(t).ID, before.TotalBytes, w.id, measured.Input.Descriptor.ID, w.output, need)
		}
		return wall
	}
	// Calibrate both requests separately and leave speech resident.
	for i := range cases {
		clearIdle()
		serve(&cases[i], false, true)
		serve(&cases[i], false, false)
	}
	memory := testcheck.Must(read(ctx))(t)
	if _, fits, _ := residentFit(cases[0].peak, memory); !fits {
		t.Fatal("the two workloads do not fit")
	}
	budget := capabilityruntime.LoadFit{Device: "cuda:0", Need: memory.TotalBytes + 1, Read: read}
	if n, err := budget.MakeRoom(ctx); err == nil || n != 0 {
		t.Fatal("impossible load admitted or evicted speech")
	}
	// Begin every arm with only speech loaded. After a retained pair the
	// picture is oldest, so reclaim it outside the timed region. The
	// release-all arm already discarded it on returning to speech.
	pair := func(fit bool) float64 {
		t.Helper()
		total := serve(&cases[0], fit, true) + serve(&cases[1], fit, !fit)
		if fit {
			m := testcheck.Must(read(ctx))(t)
			budget.Need = m.FreeBytes + cases[0].peak/2
			if n := testcheck.Must(budget.MakeRoom(ctx))(t); n != 1 {
				t.Fatalf("reset released %d sessions", n)
			}
		}
		t.Logf("pair fit=%t total=%s", fit, total)
		return float64(total)
	}
	const rounds = 5
	var control, candidate [rounds]float64
	for i := range rounds {
		if i%2 == 0 {
			control[i] = pair(false)
			candidate[i] = pair(true)
		} else {
			candidate[i] = pair(true)
			control[i] = pair(false)
		}
	}
	// A positive trial requires every pair to beat the control spread.
	// Keep wall times as evidence for that decision across machine loads.
	spread := tensorstats.ConsecutiveSpread(control[:])
	wins := 0
	for i := range rounds {
		if control[i]-candidate[i] > spread {
			wins++
		}
	}
	t.Logf("rounds beating control spread %s: %d/%d, loads %d vs %d", time.Duration(spread), wins, rounds, 2*rounds, rounds)
}

package main

import (
	"context"
	"errors"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"overgo/internal/devicelibraries"
	"overgo/internal/modelartifact"
	"overgo/internal/processmeasure"
	"overgo/internal/runrecord"
	"overgo/internal/testcheck"
)

// TestAColdRecordingLoadsEveryModelFromDisk holds a cold recording to the start a served cell's load has, none of its
// model files in memory, since a reference timed warm is no bar for a cell timed cold. ComfyUI answers a request to let
// go before it has, and a file it holds outlives a drop: the recorder asks it to give up its models and its cached
// answers, and goes on dropping the files until none is left. It records the state the run started from and the driver
// it ran under. A run ComfyUI answered in part from its cache is refused, as one that loaded less than it claims, and a
// wait on files that never leave ends with its caller, saying how much stayed.
func TestAColdRecordingLoadsEveryModelFromDisk(t *testing.T) {
	const fileBytes = 1 << 16
	// The files are kept in the user's cache folder, on a disk as the build cache is, since a tmpfs's pages are its
	// files and no drop puts them out of memory, and not in the tree, where a folder made moves its parent's time and
	// every whole-tree suite ran again after it (SQA-991).
	// A fresh home has no cache folder yet (SQA-1000).
	cache := testcheck.Must(os.UserCacheDir())(t)
	testcheck.NoError(t, os.MkdirAll(cache, 0o700))
	cold := testcheck.Must(os.MkdirTemp(cache, ".cold-run-"))(t)
	t.Cleanup(func() { testcheck.NoError(t, os.RemoveAll(cold)) })
	for folder, names := range listed {
		testcheck.NoError(t, os.MkdirAll(filepath.Join(cold, folder), 0o700))
		for _, name := range names {
			file := testcheck.Must(os.Create(filepath.Join(cold, folder, name)))(t)
			testcheck.Must(file.Write(make([]byte, fileBytes)))(t)
			// A page not yet on the disk is not dropped.
			testcheck.NoError(t, errors.Join(file.Sync(), file.Close()))
		}
	}
	// record records a cold run on comfy, whose denoiser's file stays in memory through each drop stays answers true to.
	record := func(t *testing.T, ctx context.Context, comfy *fakeComfyUI, stays func() bool) (recording, error) {
		server := httptest.NewServer(comfy)
		t.Cleanup(func() { close(comfy.quit) })
		t.Cleanup(server.Close)
		install := t.TempDir()
		testcheck.NoError(t, os.MkdirAll(filepath.Join(install, "custom_nodes"), 0o700))
		commitIn(t, install)
		rec := recorder{ultra: testcheck.Must(readFixture(filepath.Join(testcheck.RepoRoot(t), ultraFixture)))(t), recipe: testcheck.Must(modelartifact.ReadLocalImport(recipePath(t)))(t),
			server: server.URL, install: install, out: t.TempDir(), latents: []string{"598"}, poll: time.Millisecond, quietMachine: testcheck.MachineName("cold-run"),
			workBeside: func() []string { return nil }, skipQuiet: true, cold: cold,
			drop: func(path string) (uint64, uint64, error) {
				if strings.Contains(path, "diffusion_models") && stays() {
					return fileBytes, fileBytes, nil
				}
				return processmeasure.DropFromPageCache(path)
			}}
		return rec.record(ctx, "TEXT TO IMAGE")
	}

	t.Run("from the disk", func(t *testing.T) {
		var asked map[string]bool
		comfy := newFake(200, 900, 300)
		comfy.uncached, comfy.freed = true, func(body map[string]bool) { asked = body }
		drops := 0
		taken := testcheck.Must(record(t, t.Context(), comfy, func() bool {
			if !asked["unload_models"] || !asked["free_memory"] {
				t.Errorf("the files are dropped with ComfyUI asked to free %v; want its models and its cached answers first", asked)
			}
			drops++
			return drops < 3
		}))(t)
		files := map[string]bool{}
		for _, model := range taken.Models {
			files[model.Folder+"/"+model.Name] = true
		}
		if want := (runrecord.LoadCache{FileBytes: uint64(len(files)) * fileBytes}); len(files) < 2 || taken.LoadCache != want || taken.LoadCache.Start() != runrecord.LoadStartDropped {
			t.Errorf("the run started from %+v; want %+v, its %d files on the disk and none in memory", taken.LoadCache, want, len(files))
		}
		if report := devicelibraries.DriverReport(); taken.Driver != report {
			t.Errorf("the recording names the driver %q; want this machine's, %q", taken.Driver, report)
		}
		if taken.PeakCardBytes != 700 {
			t.Errorf("the run's peak reads %d; want 700, the 800 ComfyUI held before it gave its models up left out", taken.PeakCardBytes)
		}
	})
	t.Run("answered from the cache", func(t *testing.T) {
		comfy := newFake(200, 900, 300)
		comfy.freed = func(map[string]bool) {}
		if _, err := record(t, t.Context(), comfy, func() bool { return false }); err == nil || !strings.Contains(err.Error(), "707:706") {
			t.Errorf("a cold run ComfyUI answered in part from its cache ended with %v; want it refused, naming the node", err)
		}
	})
	t.Run("never let go", func(t *testing.T) {
		ctx, cancel := context.WithCancel(t.Context())
		defer cancel()
		comfy := newFake(200, 900, 300)
		comfy.freed = func(map[string]bool) {}
		_, err := record(t, ctx, comfy, func() bool { cancel(); return true })
		if !errors.Is(err, context.Canceled) || !strings.Contains(err.Error(), "stayed in memory") {
			t.Errorf("a wait on files that never leave ended with %v; want its caller's cancellation, saying how much stayed", err)
		}
	})
}

// TestADriversRecordingsAreItsOwn holds the folder a sitting keeps its recordings in to the driver's version, read from
// the driver's own report: a sitting under another driver had been skipped as already recorded.
func TestADriversRecordingsAreItsOwn(t *testing.T) {
	t.Parallel()
	for report, want := range map[string]string{
		"NVRM version: NVIDIA UNIX Open Kernel Module for x86_64  620.85.02  Release Build  (builder@)": "620.85.02",
		"NVRM version: NVIDIA UNIX x86_64 Kernel Module  615.78.08  Tue Oct 17":                         "615.78.08",
		"": "",
	} {
		if got := driverVersion(report); got != want {
			t.Errorf("the version in %q reads %q; want %q", report, got, want)
		}
	}
}

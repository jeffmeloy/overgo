package latentvideo

import (
	"bytes"
	"context"
	"errors"
	"os"
	"path/filepath"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/overgodbtest"
	"overgo/internal/safetensors"
	"overgo/internal/testcheck"
)

func TestH3LatentRetry(t *testing.T) {
	store := overgodbtest.Open(t, t.TempDir())
	selection := testcheck.Must(artifact.IdentifyBytes(artifact.KindProfile, []byte("model and precision")))(t)
	retry := ref2vaRetry{store: store, execution: "build", selection: selection}
	input := func(value string) string {
		path := filepath.Join(t.TempDir(), "input")
		testcheck.NoError(t, os.WriteFile(path, []byte(value), 0600))
		return path
	}
	guide := input("held tail")
	pass := Ref2VASample{Condition: input("prompt and references"), Width: 32, Height: 32, Frames: 22, Seed: 42, Steps: 1, Denoise: 1, Sigmas: []float32{1, 0}}
	// The producer stands in for the card. Every call writes different
	// valid latents, so replaying a pass cannot hide a new draw.
	calls := 0
	draw := func(ctx context.Context, r ref2vaRetry, stage string, p Ref2VASample, tail string, stop error) (string, error) {
		path := filepath.Join(t.TempDir(), "clip.safetensors")
		err := r.latent(ctx, stage, path, p, tail, func(context.Context) error {
			calls++
			video := make([]float32, 24*7*2*2)
			video[0] = float32(calls)
			testcheck.NoError(t, safetensors.Save(path, map[string][]float32{"video": video, "audio": make([]float32, 32*2*37)}, map[string][]int{"video": {1, 24, 7, 2, 2}, "audio": {1, 32, 2, 37}}, nil))
			return stop
		})
		return path, err
	}
	ctx := t.Context()
	first := testcheck.Must(draw(ctx, retry, "pass-one sample", pass, guide, nil))(t)
	up := Ref2VASample{Start: first, Width: 64, Height: 64, Frames: 22}
	if _, err := draw(ctx, retry, "upscale", up, "", context.Canceled); !errors.Is(err, context.Canceled) {
		t.Fatal(err)
	}
	pass.Condition = input("prompt and references")
	again := testcheck.Must(draw(ctx, retry, "pass-one sample", pass, input("held tail"), nil))(t)
	if calls != 2 || !bytes.Equal(testcheck.Must(os.ReadFile(first))(t), testcheck.Must(os.ReadFile(again))(t)) {
		t.Fatal("retry redrew the first pass")
	}
	up.Start = again
	pass.Start = testcheck.Must(draw(ctx, retry, "upscale", up, "", nil))(t)
	if calls != 3 {
		t.Fatal("read an interrupted upscale")
	}
	testcheck.Must(draw(ctx, retry, "refine sample", pass, guide, nil))(t)
	testcheck.Must(draw(ctx, retry, "upscale", up, "", nil))(t)
	testcheck.Must(draw(ctx, retry, "refine sample", pass, guide, nil))(t)
	if calls != 4 {
		t.Fatalf("warm stages ran %d calls, want four including the interruption", calls)
	}
	stopped, cancel := context.WithCancel(ctx)
	cancel()
	if _, err := draw(stopped, retry, "refine sample", pass, guide, nil); !errors.Is(err, context.Canceled) {
		t.Fatal("served a cancelled hit")
	}
	changed := retry
	changed.execution = ""
	for range 2 {
		testcheck.Must(draw(ctx, changed, "refine sample", pass, guide, nil))(t)
	}
	if calls != 6 {
		t.Fatal("uncounted build reused a checkpoint")
	}
	stale := func(name string, r ref2vaRetry, p Ref2VASample, tail string) {
		t.Helper()
		before := calls
		testcheck.Must(draw(ctx, r, "refine sample", p, tail, nil))(t)
		if calls != before+1 {
			t.Fatalf("stale hit after changing %s", name)
		}
	}
	changed.execution = "new build"
	stale("execution", changed, pass, guide)
	changed = retry
	changed.selection = testcheck.Must(artifact.IdentifyBytes(artifact.KindProfile, []byte("other policy")))(t)
	stale("selection", changed, pass, guide)
	stale("tail", retry, pass, input("changed tail"))
	p := pass
	p.Seed++
	stale("seed", retry, p, guide)
	p = pass
	p.Frames += 17
	stale("clock", retry, p, guide)
	p = pass
	p.Condition = input("new prompt")
	stale("condition", retry, p, guide)
	p = pass
	p.Start = input("other upscale")
	stale("upscale", retry, p, guide)
	p = pass
	p.DrivingAudio = []float32{1}
	stale("performance", retry, p, guide)
	path := filepath.Join(t.TempDir(), "partial")
	if err := retry.latent(ctx, "pass-one sample", path, pass, guide, func(context.Context) error {
		return os.WriteFile(path, []byte("partial"), 0600)
	}); err == nil {
		t.Fatal("published a partial latent")
	}
}

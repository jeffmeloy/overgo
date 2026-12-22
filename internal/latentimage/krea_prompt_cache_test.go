//go:build modeltest

package latentimage

import (
	"bytes"
	"testing"
	"time"

	"overgo/internal/testcheck"
)

// TestAKreaPromptMetAgainPlacesNoTextEncoder: a Krea session given back a prompt it has drawn keeps that prompt's text
// conditioning, so it copies to the card less than one layer of the text encoder holds where the prompt it left for
// placed the whole encoder and the fusion, and draws the picture its first encoding drew, byte for byte.
func TestAKreaPromptMetAgainPlacesNoTextEncoder(t *testing.T) {
	ctx := t.Context()
	first := Request{Prompt: "a red fox licking a vanilla ice cream cone in snow", Width: 256, Height: 256, Steps: 2, Seed: 42}
	other := first
	other.Prompt = "a lighthouse on a cliff at dusk"
	generator := testcheck.Must(LoadGenerator(ctx, kreaDirOrSkip(t), kreaProfileOrSkip(t), first))(t)
	defer closeReporting(t, ctx, generator)
	fresh, _ := runResidentGeneration(t, ctx, generator, first)
	// copied is what giving the session request copies to the card, and how long it takes.
	copied := func(request Request) (uint64, time.Duration) {
		t.Helper()
		before := testcheck.Must(generator.pipeline.runtime.Stats())(t)
		started := time.Now()
		testcheck.NoError(t, generator.Reset(ctx, request))
		wall := time.Since(started)
		after := testcheck.Must(generator.pipeline.runtime.Stats())(t)
		return after.Execution.HostToDeviceBytes - before.Execution.HostToDeviceBytes, wall
	}
	encoded, encodedWall := copied(other)
	runResidentGeneration(t, ctx, generator, other)
	again, againWall := copied(first)
	picture, _ := runResidentGeneration(t, ctx, generator, first)
	selected := generator.pipeline.Encoder.E.SelectLayers
	layers := uint64(selected[len(selected)-1])
	if again*layers >= encoded {
		t.Fatalf("the prompt met again copied %d bytes to the card, the new prompt %d through %d encoder layers and the fusion; want under one layer's share", again, encoded, layers)
	}
	t.Logf("a new prompt copied %d bytes in %s, the prompt met again %d bytes in %s", encoded, encodedWall, again, againWall)
	if !bytes.Equal(picture.Data, fresh.Data) {
		t.Fatal("the prompt met again drew another picture than its first encoding drew")
	}
}

// TestKreaStartup checks that opening a session costs no device transfer
// of the prompt weights. Full first-output timing includes that transfer.
func TestKreaStartup(t *testing.T) {
	ctx := t.Context()
	req := Request{Prompt: "A red cup on the table.", Width: 2048, Height: 2048, Steps: 8, Seed: 42, Preset: "eight-bit-attention"}
	generator := testcheck.Must(LoadGenerator(ctx, kreaDirOrSkip(t), kreaProfileOrSkip(t), req))(t)
	defer closeReporting(t, ctx, generator)
	stats := testcheck.Must(generator.pipeline.runtime.Stats())(t)
	if n := stats.Execution.HostToDeviceBytes; n != 0 {
		t.Fatalf("opening a session uploaded %d bytes before the first request", n)
	}
}

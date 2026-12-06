//go:build modeltest

package mediacapability

import (
	"context"
	"encoding/json"
	"os"
	"strings"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/capabilityruntime"
	"overgo/internal/latentvideo"
	"overgo/internal/modelrecipe"
	"overgo/internal/modelrecipetest"
	"overgo/internal/modeltest"
	"overgo/internal/overgodb"
	"overgo/internal/processmeasure"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// TestVideoPromptEncodesBeforeLoadAndReusesRows holds the prompt-before-load
// contract introduced by 835d439d4: the first prompt-form request encodes its
// prompts on the card and releases UMT5 before loading the denoiser so cold
// peak VRAM stays bounded, caching the prompt rows in host memory. A second
// fresh session serving the same prompt reuses the cached rows with zero text
// encoder work and draws the exact same clip byte for byte.
func TestVideoPromptEncodesBeforeLoadAndReusesRows(t *testing.T) {
	wan := modeltest.Directory(t, "Wan2.1-T2V-1.3B")
	profile := testcheck.Must(latentvideo.ResolveProfile(wan))(t)
	if _, err := os.Stat(latentvideo.WanTextConditioningSpec(wan, 1).EncoderCheckpoint); err != nil {
		t.Fatalf("UNAVAILABLE: encoder checkpoint absent: %v", err)
	}
	profileContent := testcheck.Must(profile.Content())(t)
	modelID := testutil.ArtifactID(t, artifact.KindModel, "wan-prompt-beside-load")
	definition := testcheck.Must(modelrecipe.GenerationDefinition(modelrecipe.ModuleLatentVideoPrepare, modelID, profile.ID))(t)
	program := testcheck.Must(modelrecipe.CompileCapability(definition))(t)
	raw := testcheck.Must(json.Marshal(latentvideo.WanRequest{
		Prompt: "a grey heron lifts off over still water at first light, held for the load test",
		Seed:   47, Frames: 5, Width: 32, Height: 16, Steps: 2,
	}))(t)
	// serve gives the request to a fresh capability and store, releasing idle GPU sessions afterwards.
	serve := func(name string) ([]byte, string) {
		t.Helper()
		store := testcheck.Must(overgodb.Open(t.TempDir()))(t)
		defer store.Close()
		defer func() {
			if _, err := capabilityruntime.ReleaseIdleSessions(context.Background()); err != nil {
				t.Error(err)
			}
		}()
		publishArtifactExtent(t, store, modelID, wan)
		if _, err := store.Commit(t.Context(), artifact.Batch{Key: "test/video-prompt-load-profile", Contents: []artifact.Content{profileContent}}); err != nil {
			t.Fatal(err)
		}
		ctx, stages := processmeasure.WithStages(t.Context())
		started := time.Now()
		output, err := testVideoCapability(t).Execute(ctx, store, wan, modelrecipetest.CandidateExecution(t, store, program), string(raw))
		wall := time.Since(started)
		testcheck.NoError(t, err)
		video, ok := capabilityruntime.Unwrap(output).(latentvideo.EncodedVideo)
		if !ok {
			t.Fatalf("video output type=%T", output)
		}
		var parts strings.Builder
		if _, err := stages.Report(&parts, wall); err != nil {
			t.Fatalf("the %s request's parts are no division of it: %v", name, err)
		}
		t.Logf("the %s request took %.2f s:\n%s", name, wall.Seconds(), parts.String())
		return video.Data, parts.String()
	}
	first, firstParts := serve("first")
	for _, present := range []string{"text encoder run", "model session leased", "prompt rows awaited"} {
		if !strings.Contains(firstParts, present) {
			t.Errorf("the first request's parts hold no %q", present)
		}
	}
	second, secondParts := serve("second")
	for _, absent := range []string{"text encoder run", "text encoder weights read"} {
		if strings.Contains(secondParts, absent) {
			t.Errorf("the second request's parts hold %q: cached prompt rows were not reused", absent)
		}
	}
	for _, present := range []string{"model session leased", "prompt rows awaited"} {
		if !strings.Contains(secondParts, present) {
			t.Errorf("the second request's parts hold no %q", present)
		}
	}
	if string(second) != string(first) {
		t.Error("a second session reusing cached prompt rows drew another clip")
	}
}

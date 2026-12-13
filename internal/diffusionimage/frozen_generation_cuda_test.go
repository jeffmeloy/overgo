//go:build modeltest

package diffusionimage

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/devicestats"
	"overgo/internal/latentimage"
	"overgo/internal/mediatest"
	"overgo/internal/modelartifact"
	"overgo/internal/modelrecipe"
	"overgo/internal/overgodbtest"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
	"overgo/internal/testcheck"
	"overgo/internal/workflowruntime"
)

// Protocol: image_video_protocol.json; accepted samples: image_video_latent_images.json,
// acquisition 7a5f4da7. These noisy smoke images establish no semantic quality.
func TestFrozenDiffusionGeneration(t *testing.T) {
	liveRoots := testcheck.Must(dataroot.Resolve())(t)
	privateRoots, store := overgodbtest.ScratchDataRoot(t, filepath.Dir(liveRoots.Store))
	directory := overgodbtest.StageModel(t, privateRoots, artifactDir(t))
	weights, err := filepath.Glob(filepath.Join(directory, "*.safetensors"))
	if err != nil || len(weights) != 1 {
		t.Fatalf("required single-checkpoint inventory: files=%v error=%v", weights, err)
	}
	inventory, err := modelartifact.FromFiles(t.Context(), directory, []modelartifact.FileSpec{
		{Path: filepath.Join(directory, "config.json"), Name: "config", Role: artifact.ComponentConfig},
		{Path: weights[0], Name: "weights", Role: artifact.ComponentWeights},
	}, nil)
	testcheck.NoError(t, err)
	if inventory.Manifest.ID.String() != "model:sha256:5641a228dd9f9991ede664f1988615c62839896e51016777d1d301766278b939" {
		t.Fatal("frozen model changed", inventory.Manifest.ID)
	}
	definition, err := modelrecipe.GenerationDefinition(modelrecipe.ModuleDiffusionImagePrepare, inventory.Manifest.ID, artifact.ID{})
	testcheck.NoError(t, err)
	if definition.ID.String() != "recipe:sha256:4f0b3b9dbad24278519b1a046195978ab0960c52c0b4b40a2d52e0bcec873e9d" {
		t.Fatal("frozen recipe changed", definition.ID)
	}
	program, err := modelrecipe.CompileCapability(definition)
	testcheck.NoError(t, err)
	batch, err := inventory.Batch(t.Name() + "/inventory")
	testcheck.NoError(t, err)
	if _, err := artifact.CommitBatch(t.Context(), store, batch); err != nil {
		t.Fatal(err)
	}
	// The outputs are the protocol's recorded originals of 2026-08-27, which
	// the code draws again since the run of 2026-10-18: the pictures the
	// coverage bound on 2026-09-13 differ from them by two pixels and by one
	// pixel of 65,536, each by one level, a rounding the kernels moved by and
	// back, and this test was pinned to those until 2026-10-25.
	cases := []struct {
		request       Request
		input, output string
	}{
		{Request{Seed: 5, Steps: 8, Height: 256, Width: 256}, "ab444aa99af1a85d3b6a2b64fb7459892048e244112cc4e3f88101d797c377ea", "43cb008447732762135bf0dd0d0c106f10277785d460b5481d8a7dfe40599319"},
		{Request{Seed: 105, Steps: 8, Height: 256, Width: 256}, "2b9ae1a1da5bce737b548e20c27223dab9a351ba6e45dcd81c813fc63fc119dd", "0313903cf4506b5beeb9d04c7aad008a44cc37a96ca2abcdb3b02cca8c0c679e"},
	}
	generator, err := LoadResidentGenerator(t.Context(), directory, cases[0].request)
	testcheck.NoError(t, err)
	t.Cleanup(func() {
		if err := generator.Close(context.WithoutCancel(t.Context())); err != nil {
			t.Error(err)
		}
	})
	executor, err := workflowruntime.NewForProgram(store, program)
	testcheck.NoError(t, err)
	testcheck.NoError(t, RegisterRuntime(executor, inventory.Manifest.ID, generator))
	for index, tc := range cases {
		t.Run(fmt.Sprintf("case-%d", index+1), func(t *testing.T) {
			input, err := artifact.JSONContent(artifact.JSONContract(artifact.KindFile, "overgo.image-gen-input.v1"), tc.request)
			testcheck.NoError(t, err)
			if input.Descriptor.ID.String() != "file:sha256:"+tc.input {
				t.Fatal("frozen request changed")
			}
			want, err := os.ReadFile(filepath.Join(testcheck.RepoRoot(t), "assets", tc.output+".png"))
			testcheck.NoError(t, err)
			if testcheck.Must(artifact.IdentifyBytes(artifact.KindOutput, want))(t).DigestHex() != tc.output {
				t.Fatal("frozen asset file changed")
			}
			operation, err := workflowruntime.ExecutionID(definition.ID, t.Name())
			testcheck.NoError(t, err)
			before, err := generator.forward.Stats(t.Context())
			testcheck.NoError(t, err)
			var hostBefore, hostAfter runtime.MemStats
			runtime.ReadMemStats(&hostBefore)
			started := time.Now()
			result, err := executor.ExecuteProgram(t.Context(), t.Name(), operation, nil, program, map[recipe.PortName]workflowruntime.Value{definition.Inputs[0].Name: workflowruntime.ArtifactValue(definition.Inputs[0].Data, tc.request, input)})
			wall := time.Since(started)
			runtime.ReadMemStats(&hostAfter)
			testcheck.NoError(t, err)
			after, err := generator.forward.Stats(t.Context())
			testcheck.NoError(t, err)
			if result.Run.Outcome != runrecord.OutcomeSucceeded || result.Run.Recipe != definition.ID || len(result.Run.Inputs) != 1 || result.Run.Inputs[0] != input.Descriptor.ID || len(result.Run.Outputs) != 1 {
				t.Fatalf("frozen lineage changed: %+v", result.Run)
			}
			value, ok := result.Outputs[definition.Outputs[0].Name].Single()
			if !ok {
				t.Fatal("missing scalar image")
			}
			image, ok := value.Value.(latentimage.EncodedImage)
			// The picture is held by its decoded RGBA pixels and dimensions through testutil.CanonicalPixels
			// so PNG deflate bitstream changes across Go toolchains or compression levels never reject bit-identical pixels.
			if !ok || image.Width != tc.request.Width || image.Height != tc.request.Height ||
				!bytes.Equal(mediatest.CanonicalPixels(t, image.Data), mediatest.CanonicalPixels(t, want)) {
				t.Fatal("frozen image pixels or geometry changed")
			}
			// EncodePlanarPNG rejects every non-finite float before quantization.
			// Require fresh device execution; a stored output alone cannot pass. A later request replays the graphs the
			// first captured, so its kernels run inside graph launches.
			launched := func(stats devicestats.ExecutionStats) uint64 { return stats.KernelLaunches + stats.GraphLaunches }
			if launched(after.Execution) <= launched(before.Execution) || after.Execution.DeviceToHostBytes <= before.Execution.DeviceToHostBytes {
				t.Fatal("request performed no GPU work")
			}
			measurement, err := json.Marshal(map[string]any{"case": t.Name(), "model": inventory.Manifest.ID, "recipe": definition.ID, "input": input.Descriptor.ID, "output": result.Run.Outputs[0], "run": result.Run.ID, "request_ns": wall.Nanoseconds(), "allocated_bytes": hostAfter.TotalAlloc - hostBefore.TotalAlloc, "before": before, "after": after, "phases": result.NodeWalls, "minimum": image.Minimum, "maximum": image.Maximum, "scope": "Shared GPU correctness; one resident generator; request includes temporary-store publication, excludes loading and close. Per-session counters are not whole-device usage. No isolated performance claim."})
			testcheck.NoError(t, err)
			t.Logf("CURRENT_MEDIA %s", measurement)
		})
	}
	testcheck.NoError(t, generator.Close(context.WithoutCancel(t.Context())))
	if err := generator.Reset(t.Context(), cases[0].request); err == nil {
		t.Fatal("closed generator accepted work")
	}
	t.Log("resource: task=SimpleDiffusion state=not_busy scope=owned-session close=completed")
}

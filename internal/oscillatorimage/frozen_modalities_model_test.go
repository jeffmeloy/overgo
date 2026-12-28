//go:build modeltest

package oscillatorimage

import (
	"bytes"
	"cmp"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"testing"
	"time"

	"overgo/internal/artifact"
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

// Frozen cases: image_video_protocol.json, routed_images.json and
// conditioned_videos.json. Corrected GIFs preserve pixels and cumulative timing.
// This is CPU smoke acceptance; independent frames establish no motion quality.
func TestFrozenUn0Modalities(t *testing.T) {
	directory := artifactDir(t)
	for _, path := range []string{filepath.Join(directory, "config.json"), filepath.Join(directory, "model.safetensors"), referenceFixturePath(t, "un0_dynamics_golden.json"), referenceFixturePath(t, "un0_generator_golden.json")} {
		if _, err := os.Stat(path); err != nil {
			t.Fatalf("required acceptance fixture %s: %v", path, err)
		}
	}
	roots, store := overgodbtest.DataRoot(t)
	staged := filepath.Join(roots.Models, filepath.Base(directory))
	testcheck.NoError(t, os.MkdirAll(staged, 0o755))
	for _, name := range []string{"config.json", "model.safetensors"} {
		data := testcheck.Must(os.ReadFile(filepath.Join(directory, name)))(t)
		testcheck.NoError(t, os.WriteFile(filepath.Join(staged, name), data, 0o600))
	}
	inventory := testcheck.Must(modelartifact.FromFiles(t.Context(), staged, []modelartifact.FileSpec{
		{Path: filepath.Join(staged, "config.json"), Name: "config", Role: artifact.ComponentConfig},
		{Path: filepath.Join(staged, "model.safetensors"), Name: "weights", Role: artifact.ComponentWeights},
	}, nil))(t)
	if got := inventory.Manifest.ID.String(); got != "model:sha256:04097c8ba3345cdb75cb258c4424643da57dd649cb0b46fb1bad63640303bb81" {
		t.Fatalf("frozen model changed: %s", got)
	}
	batch := testcheck.Must(inventory.Batch(t.Name() + "/inventory"))(t)
	if _, err := artifact.CommitBatch(t.Context(), store, batch); err != nil {
		t.Fatal(err)
	}
	model := loadArtifactModel(t)
	// Each case is held to the output the coverage accepted for its request (mediatest.AcceptedOutput): a picture, the
	// sample of that name, by its pixels; a clip by its run's output and its sample's bytes.
	type frozenCase struct {
		request                 any
		input, accepted, sample string
	}
	for _, group := range []struct {
		name     string
		prepare  recipe.ModuleID
		recipeID string
		cases    []frozenCase
	}{
		{"image", modelrecipe.ModuleOscillatorImagePrepare, "recipe:sha256:213d890a8988e995e520dda1178fcbcc446e006f69b01316bde61300b11c1415", []frozenCase{
			{Request{Class: 1, Seed: 111}, "8e601d036e88e152f15809ac993be461f9835d6241e54d851a42946195f3fbfb", "Un-0/image-gen/1", ""},
			{Request{Class: 1, Seed: 11}, "82b9edbba80bbd74c5f6e3df94b3a7af504d2ffce8e690e91cca7da6a454172a", "Un-0/image-gen/2", ""},
		}},
		{"video", modelrecipe.ModuleOscillatorVideoPrepare, "recipe:sha256:4f6267a0ddb44c1357c11ec4229706cabdeabdd7d946fa9cfc90a9b9a9448e9e", []frozenCase{
			{VideoRequest{Class: 1, Seed: 11, Frames: 12, Scale: 2}, "1d74176e310fa363bf987866df9d59bf942e301d2d326dbd501ac2b8bc01e80d", "Un-0/video-gen/1", "bbae395b6153b0f2581e72ba32f9c4b77c120ec04d47c8a127efb78fa8ed7448.gif"},
			{VideoRequest{Class: 1, Seed: 111, Frames: 12, Scale: 2}, "0bf08dc9e7fa42a77c7a375466cf0809af3cfc223fe31a027b8efdd064d6e48e", "Un-0/video-gen/2", "4869d07c17d398a6c5081b00c96a5a99402fbd4504980e659d81d68c6ef7c658.gif"},
		}},
	} {
		definition := testcheck.Must(modelrecipe.GenerationDefinition(group.prepare, inventory.Manifest.ID, artifact.ID{}))(t)
		if definition.ID.String() != group.recipeID {
			t.Fatalf("%s recipe changed: %s", group.name, definition.ID)
		}
		program := testcheck.Must(modelrecipe.CompileCapability(definition))(t)
		executor := testcheck.Must(workflowruntime.NewForProgram(store, program))(t)
		testcheck.NoError(t, RegisterRuntime(executor, inventory.Manifest.ID, model))
		for index, tc := range group.cases {
			t.Run(fmt.Sprintf("%s/%d", group.name, index+1), func(t *testing.T) {
				input, err := artifact.JSONContent(artifact.DocumentContract{Kind: artifact.KindFile, MediaType: artifact.JSONMediaType, Schema: "overgo." + group.name + "-gen-input.v1"}, tc.request)
				testcheck.NoError(t, err)
				if input.Descriptor.ID.String() != "file:sha256:"+tc.input {
					t.Fatal("frozen input changed")
				}
				accepted := mediatest.AcceptedOutput(t, tc.accepted)
				want, err := os.ReadFile(filepath.Join(testcheck.RepoRoot(t), "assets", cmp.Or(tc.sample, accepted+".png")))
				testcheck.NoError(t, err)
				operation, err := workflowruntime.ExecutionID(definition.ID, t.Name())
				testcheck.NoError(t, err)
				var before, after runtime.MemStats
				runtime.ReadMemStats(&before)
				started := time.Now()
				result, err := executor.ExecuteProgram(t.Context(), t.Name(), operation, nil, program, map[recipe.PortName]workflowruntime.Value{
					definition.Inputs[0].Name: workflowruntime.ArtifactValue(recipe.DataClassConditioning, tc.request, input),
				})
				wall := time.Since(started)
				runtime.ReadMemStats(&after)
				testcheck.NoError(t, err)
				if result.Run.Outcome != runrecord.OutcomeSucceeded || len(result.Run.Outputs) != 1 {
					t.Fatalf("frozen output/lineage changed: %+v", result.Run)
				}
				value, ok := result.Outputs[definition.Outputs[0].Name].Single()
				if !ok {
					t.Fatal("missing scalar output")
				}
				// A picture is held by its decoded RGBA pixels (testutil.CanonicalPixels), independent of PNG deflate
				// version or level; a clip by its bytes and its run's output identity.
				switch output := value.Value.(type) {
				case latentimage.EncodedImage:
					if !bytes.Equal(mediatest.CanonicalPixels(t, output.Data), mediatest.CanonicalPixels(t, want)) {
						t.Fatal("encoded pixels changed")
					}
				case EncodedVideo:
					if result.Run.Outputs[0].String() != "output:sha256:"+accepted || !bytes.Equal(output.Data, want) {
						t.Fatalf("encoded frames or timing changed: %+v", result.Run)
					}
				default:
					t.Fatalf("unexpected output %T", output)
				}
				// Inspect floats before quantization; equality of encoded bytes alone
				// cannot rule out a non-finite value concealed by the converter.
				request := Request{}
				frames := 1
				switch r := tc.request.(type) {
				case Request:
					request = r
				case VideoRequest:
					request = Request{Class: r.Class, Seed: r.Seed}
					frames = r.Frames
				}
				for frame := range frames {
					pixels := testcheck.Must(generatePlanar(t, model, Request{Class: request.Class, Seed: request.Seed + int64(frame)}))(t)
					for _, pixel := range pixels {
						if math.IsNaN(float64(pixel)) || math.IsInf(float64(pixel), 0) {
							t.Fatal("non-finite prequantization pixel")
						}
					}
				}
				measurement, err := json.Marshal(struct {
					Case                              string `json:"case"`
					Model, Recipe, Input, Output, Run artifact.ID
					WallNS                            int64                      `json:"wall_ns"`
					AllocatedBytes                    uint64                     `json:"allocated_bytes"`
					Stages                            []workflowruntime.NodeWall `json:"stages"`
					Scope                             string                     `json:"scope"`
				}{t.Name(), inventory.Manifest.ID, definition.ID, input.Descriptor.ID, result.Run.Outputs[0], result.Run.ID, wall.Nanoseconds(), after.TotalAlloc - before.TotalAlloc, result.NodeWalls, "CPU recipe execution and temporary-store publication; one shared model residency; no GPU allocation or isolated performance claim. Float inspection and native reference checks are separate."})
				testcheck.NoError(t, err)
				t.Logf("CURRENT_MEDIA %s", measurement)
			})
		}
	}
}

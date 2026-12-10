//go:build modeltest

package sensenovarecipe

import (
	"context"
	"encoding/json"
	"fmt"
	"path/filepath"
	"runtime"
	"slices"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/cuda/device"
	"overgo/internal/cuda/driver"
	"overgo/internal/dataroot"
	"overgo/internal/jsonfile"
	"overgo/internal/latentimage"
	"overgo/internal/media"
	"overgo/internal/modelartifact"
	"overgo/internal/modelrecipe"
	"overgo/internal/overgodb"
	"overgo/internal/overgodbtest"
	"overgo/internal/recipe"
	"overgo/internal/routedlm"
	"overgo/internal/runrecord"
	"overgo/internal/strictjson"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
	"overgo/internal/workflowruntime"
)

// senseNovaFrozenNative is upstream SenseNova's own trajectory for each frozen request, run on this card
// (scripts/python_golden_references/sensenova_frozen_native.py): every step's next latent at its probes.
var senseNovaFrozenNative = filepath.FromSlash("../../fixtures/sensenova/frozen_native.json")

// frozenNativeOracle is senseNovaFrozenNative: the upstream code it ran and the trajectory of each frozen case.
type frozenNativeOracle struct {
	Schema string             `json:"schema"`
	Source generationSource   `json:"source"`
	Cases  []frozenNativeCase `json:"cases"`
}

// frozenNativeCase is one frozen case's input, the request that input carries and the trajectory upstream's own
// sampling loop drew for it, each step's next latent at its probes.
type frozenNativeCase struct {
	Case    string            `json:"case"`
	Input   string            `json:"input"`
	Request GenerationRequest `json:"request"`
	Steps   []generationStep  `json:"steps"`
}

// TestFrozenSenseNovaGeneration runs each frozen request (denominator and immutable artifacts:
// docs/image_video_protocol.json) through the recipe and holds its picture to upstream SenseNova's own trajectory for
// that request on this card (senseNovaFrozenNative), as the production picture is held (holdNativePicture): the
// pictures the coverage accepted were drawn on sm_86 and part from this card's in a third to a half of their values
// while every upstream probe holds here.
func TestFrozenSenseNovaGeneration(t *testing.T) {
	var native frozenNativeOracle
	testcheck.NoError(t, jsonfile.Decode(senseNovaFrozenNative, &native))
	if native.Schema != "overgo.sensenova-frozen-native/v1" {
		t.Fatalf("%s schema=%q", senseNovaFrozenNative, native.Schema)
	}
	checkGenerationSource(t, native.Source)
	roots := testcheck.Must(dataroot.Resolve())(t)
	referenceStore := testcheck.Must(overgodb.OpenReadOnly(overgodbtest.LiveStore(roots.Store)))(t)
	t.Cleanup(func() {
		if err := referenceStore.Close(); err != nil {
			t.Error(err)
		}
	})
	privateRoots, store := overgodbtest.ScratchDataRoot(t, filepath.Dir(roots.Store))
	directory := overgodbtest.StageModel(t, privateRoots, testutil.ModelArtifactDir(t, "SenseNova-U1-8B-MoT-Infographic-V3"))
	inventory := testcheck.Must(modelartifact.FromHFPath(directory))(t)
	if inventory.Manifest.ID.String() != "model:sha256:03a237541f9d21f2c0fd477e5f29b56fecaf5dfa26a8cadc8da69aa5e3a42476" {
		t.Fatal("frozen model changed", inventory.Manifest.ID)
	}
	profile := testcheck.Must(routedlm.InspectFlowProfile(directory))(t)
	definition := testcheck.Must(modelrecipe.GenerationDefinition(modelrecipe.ModuleRoutedImagePrepare, inventory.Manifest.ID, profile.ID))(t)
	if definition.ID.String() != "recipe:sha256:5a729e98ef825033d4073d0d0046ef3e63cfb6a519f8076bda01a29d151569ee" {
		t.Fatal("frozen recipe/profile changed", definition.ID)
	}
	program := testcheck.Must(modelrecipe.CompileCapability(definition))(t)
	batch := testcheck.Must(inventory.Batch(t.Name() + "/inventory"))(t)
	profileContent := testcheck.Must(profile.Content())(t)
	batch.Contents = append(batch.Contents, profileContent)
	if _, err := artifact.CommitBatch(t.Context(), store, batch); err != nil {
		t.Fatal(err)
	}
	generator := testcheck.Must(LoadGenerator(t.Context(), store, directory, definition))(t)
	t.Cleanup(func() {
		if err := generator.Close(context.WithoutCancel(t.Context())); err != nil {
			t.Error(err)
		}
	})
	var library *driver.Library
	testcheck.NoError(t, generator.worker.Do(t.Context(), func(state *device.State) error { library = state.Driver; return nil }))
	executor := testcheck.Must(workflowruntime.NewForProgram(store, program))(t)
	// The recipe runs the generator's own stages (RegisterRuntime's), its decode keeping the latent the picture is
	// drawn from, which each case holds to upstream's trajectory.
	var latent []float32
	testcheck.NoError(t, workflowruntime.RegisterContextPipeline(executor, inventory.Manifest.ID,
		modelrecipe.ModuleRoutedImagePrepare, generator.prepare,
		modelrecipe.ModuleRoutedImageIntegrate, generator.integrate,
		modelrecipe.ModuleRoutedImageDecode, func(ctx context.Context, features generationFeatures) (latentimage.EncodedImage, error) {
			latent = features.patches
			return generator.decode(ctx, features)
		},
		latentimage.PNGContent,
	))
	for index, tc := range []struct{ input, name string }{
		{"818cf1f980c17a498039c0efa4f007e630877424592b5c2013255c36f0223f43", "SenseNova-U1-8B-MoT-Infographic-V3/image-gen/1"},
		{"f3caa7db1e6aef43ec9a0caddff9971ab23e94a6e9a8b316eea6d2debcc59e10", "SenseNova-U1-8B-MoT-Infographic-V3/image-gen/2"},
		{"44ae255ebc22b8ab3adea63bde557ce5b85b6020aa993a015c411dd06b18fc42", "SenseNova-U1-8B-MoT-Infographic-V3/image-gen/3"},
	} {
		t.Run(fmt.Sprintf("case-%d", index+1), func(t *testing.T) {
			inputID, err := artifact.ParseID("file:sha256:" + tc.input)
			testcheck.NoError(t, err)
			input, present, err := artifact.ReadContent(t.Context(), referenceStore, inputID)
			if err != nil || !present {
				t.Fatalf("required frozen input %s: present=%v error=%v", inputID, present, err)
			}
			testcheck.NoError(t, input.Validate())
			var request GenerationRequest
			testcheck.NoError(t, strictjson.DecodeBytes(input.Data, &request))
			at := slices.IndexFunc(native.Cases, func(held frozenNativeCase) bool { return held.Case == tc.name })
			if at < 0 {
				t.Fatalf("%s holds no trajectory for %s", senseNovaFrozenNative, tc.name)
			}
			held := native.Cases[at]
			if held.Input != inputID.String() || held.Request != request || len(held.Steps) != request.Steps {
				t.Fatalf("%s holds %d steps of upstream's trajectory for %s %+v; the case runs %s %+v", senseNovaFrozenNative, len(held.Steps), held.Input, held.Request, inputID, request)
			}
			latent = nil
			operation, err := workflowruntime.ExecutionID(definition.ID, t.Name())
			testcheck.NoError(t, err)
			before := library.ExecutionStats()
			var hostBefore, hostAfter runtime.MemStats
			runtime.ReadMemStats(&hostBefore)
			started := time.Now()
			result, err := executor.ExecuteProgram(t.Context(), t.Name(), operation, nil, program, map[recipe.PortName]workflowruntime.Value{definition.Inputs[0].Name: workflowruntime.ArtifactValue(definition.Inputs[0].Data, request, input)})
			wall := time.Since(started)
			runtime.ReadMemStats(&hostAfter)
			testcheck.NoError(t, err)
			if result.Run.Outcome != runrecord.OutcomeSucceeded || result.Run.Recipe != definition.ID || len(result.Run.Inputs) != 1 || result.Run.Inputs[0] != inputID || len(result.Run.Outputs) != 1 {
				t.Fatalf("frozen lineage changed: %+v", result.Run)
			}
			value, ok := result.Outputs[definition.Outputs[0].Name].Single()
			if !ok {
				t.Fatal("missing scalar image")
			}
			// The picture is held by its decoded RGBA pixels and dimensions (senseNovaPicture), so a PNG deflate bitstream
			// that changes across Go toolchains or compression levels never moves its pin.
			image, ok := value.Value.(latentimage.EncodedImage)
			if !ok || image.Width != request.Width || image.Height != request.Height {
				t.Fatal("frozen dimensions changed")
			}
			if latent == nil {
				t.Fatal("the recipe's decode kept no latent")
			}
			// The served picture records the preset it ran, which the scorecard reads its time with (image-presets).
			if preset := media.PresetOf(image); !preset.Ran() || preset.Width != request.Width || preset.Height != request.Height || preset.Steps != request.Steps {
				t.Fatalf("the frozen picture records the preset %+v; want the request's size and steps", preset)
			}
			// The shared PNG encoder rejects non-finite floats before quantization.
			after := library.ExecutionStats()
			if after.KernelLaunches <= before.KernelLaunches || after.DeviceToHostBytes <= before.DeviceToHostBytes {
				t.Fatal("request performed no GPU work")
			}
			holdNativePicture(t, "sensenovarecipe/"+t.Name(), "upstream SenseNova's own trajectory for the request on this card (fixtures/sensenova/frozen_native.json), its last step's next latent",
				latent, held.Steps[len(held.Steps)-1].NextZ, senseNovaPicture(t, image.Data))
			row, err := json.Marshal(map[string]any{"case": t.Name(), "model": inventory.Manifest.ID, "recipe": definition.ID, "input": inputID, "output": result.Run.Outputs[0], "run": result.Run.ID, "request": request, "request_ns": wall.Nanoseconds(), "allocated_bytes": hostAfter.TotalAlloc - hostBefore.TotalAlloc, "before": before, "after": after, "owned_memory": library.MemoryStats(), "phases": result.NodeWalls, "minimum": image.Minimum, "maximum": image.Maximum, "scope": "Shared GPU correctness, one loaded generator. Request includes temporary-store publication, excludes inventory/load/close. Owned GPU counters and process allocation deltas are not whole-device metrics. No matched speedup claim."})
			testcheck.NoError(t, err)
			t.Logf("CURRENT_MEDIA %s", row)
		})
	}
	testcheck.NoError(t, generator.Close(context.WithoutCancel(t.Context())))
	if stats := library.MemoryStats(); stats.CurrentBytes != 0 || stats.Allocations != 0 {
		t.Fatalf("generator leaked owned allocations: %+v", stats)
	}
	t.Log("resource: task=SenseNova state=not_busy scope=owned-session current_bytes=0")
}

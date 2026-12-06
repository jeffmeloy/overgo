//go:build modeltest

package sensenovarecipe

import (
	"cmp"
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/cuda/device"
	"overgo/internal/cuda/driver"
	"overgo/internal/dataroot"
	"overgo/internal/latentimage"
	"overgo/internal/media"
	"overgo/internal/mediatest"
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

// Denominator and immutable artifacts: docs/image_video_protocol.json.
// Exact output equality retains the original reviews, including smoke defects.
func TestFrozenSenseNovaGeneration(t *testing.T) {
	root := testcheck.RepoRoot(t)
	roots := testcheck.Must(dataroot.Resolve())(t)
	referenceStore := testcheck.Must(overgodb.OpenReadOnly(cmp.Or(os.Getenv("OVERGO_SMOKE_REFERENCE_STORE"), roots.Store)))(t)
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
	testcheck.NoError(t, RegisterRuntime(executor, inventory.Manifest.ID, generator))
	for index, tc := range []struct {
		input, output string
		byEnv         map[string]string
	}{
		{"818cf1f980c17a498039c0efa4f007e630877424592b5c2013255c36f0223f43", "e652ebc738f538475c2ce188ac4b2f4daca3e00fd0f9b1ee0b322d603c9c9a7d", map[string]string{"cublaslt-130800-sm89-114sm": "c7e42b2b2aa1d1755a909df4c90e13ad07ad4f078daee479d1f7daebe0f1b4ea"}},
		{"f3caa7db1e6aef43ec9a0caddff9971ab23e94a6e9a8b316eea6d2debcc59e10", "5f3a56dff6b7a4a9e96d3d129082fdc349717357ff48d54454ff9535fb0cce68", map[string]string{"cublaslt-130800-sm89-114sm": "bf1dca1b639b9d7d366c2d813a0f049e6b63d18afbdf3fdceb4093ae062d8ac8"}},
		{"44ae255ebc22b8ab3adea63bde557ce5b85b6020aa993a015c411dd06b18fc42", "e8bf6ac4f2f33364f1852d807d7953acbe348c196cc76943552a8963a1811637", map[string]string{"cublaslt-130800-sm89-114sm": "51aaa958f81782ebac805420b7c52d65bda85feb7ddebfc692d1539668fe0e82"}},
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
			want, err := os.ReadFile(filepath.Join(root, "assets", tc.output+".png"))
			testcheck.NoError(t, err)
			if testcheck.Must(artifact.IdentifyBytes(artifact.KindOutput, want))(t).DigestHex() != tc.output {
				t.Fatal("frozen asset file changed")
			}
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
			// The picture is held by its decoded RGBA pixels and dimensions through mediatest.PixelDigest
			// so PNG deflate bitstream changes across Go toolchains or compression levels never reject bit-identical pixels.
			image, ok := value.Value.(latentimage.EncodedImage)
			if !ok || image.Width != request.Width || image.Height != request.Height {
				t.Fatal("frozen dimensions changed")
			}
			gotDigest := mediatest.PixelDigest(t, image.Data)
			wantDigest := expectedSenseNovaDigest(t, mediatest.PixelDigest(t, want), tc.byEnv)
			if gotDigest != wantDigest {
				t.Fatalf("frozen pixels changed: got=%s want=%s", gotDigest, wantDigest)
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

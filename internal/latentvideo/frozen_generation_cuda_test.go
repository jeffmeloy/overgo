//go:build modeltest

package latentvideo

import (
	"bytes"
	"cmp"
	"context"
	"encoding/json"
	"fmt"
	"image/color"
	"image/gif"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/cuda/device"
	"overgo/internal/cuda/driver"
	"overgo/internal/dataroot"
	"overgo/internal/latentimage"
	"overgo/internal/modelartifact"
	"overgo/internal/modelrecipe"
	"overgo/internal/overgodb"
	"overgo/internal/overgodbtest"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
	"overgo/internal/strictjson"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
	"overgo/internal/workflowruntime"
)

// Inputs are frozen by image_video_protocol; accepted bundles correct GIF
// cadence and LiveEdit's signed pixel range without changing model arithmetic.
func TestFrozenLatentVideoGeneration(t *testing.T) {
	root := testcheck.RepoRoot(t)
	roots := testcheck.Must(dataroot.Resolve())(t)
	reference := testcheck.Must(overgodb.OpenReadOnly(cmp.Or(os.Getenv("OVERGO_SMOKE_REFERENCE_STORE"), roots.Store)))(t)
	t.Cleanup(func() {
		if err := reference.Close(); err != nil {
			t.Error(err)
		}
	})
	for _, edit := range []bool{false, true} {
		name := "Wan2.1-T2V-1.3B"
		if edit {
			name = "LiveEdit"
		}
		t.Run(name, func(t *testing.T) {
			fixture := newFrozenVideoFixture(t, edit)
			// The accepted clips, with their runs and reviews: docs/verification/image-video-coverage.json.
			// Asset hashes hold the original b02a618d0/61b87a5ac clips; Wan's servedOutput digests hold the
			// deterministic post-835d439d4 outputs (attention_flash_bf16_f32, BF16 GELU+bias, 3-axis RoPE),
			// verified against ComfyUI in TestTheOfficialWanLatentMeetsItsFloor (11.29 dB latent / 24.10 dB
			// decoded frames) and TestEachConditionedBlockMatchesComfyUIs (57.7-58.9 dB block parity).
			cases := []struct {
				inputs       []string
				output       string
				servedOutput string
			}{
				{[]string{"548efce9b4a867734a22f75d4fdb1c00faa9582945fd355f853fdeb71de5ecc9"}, "96f0c149df823f70ccdc5812f66c1b009ecf736afda5f5d17e29ae6e310dfad7", "e0392477c8779809608656fa3f7d1711e8300de4dfec219f6fbbbed0d54a1b34"},
				{[]string{"ddb180564d8a0a1fdacff9ce2f3276a3282a00b96af71957eda687646d7b8680"}, "f8c3138beedbe58a280de842400455693361d6b9eec5a03351bbff716a23f277", "cc64cdb452d346ea8a8d119f3d1127af1931390b5cd41fd17fd2e0623d22ffc9"},
				{[]string{"364be3ce53202ce6b5be13d1265ff1e909f6c232b1796f06c73d451fad326a72"}, "2ce1f2aaf69c6b607ddef496cd6bc50b60264746e304de3a3d0c820c5fe327e8", ""},
			}
			if edit {
				// The editor's request decodes to values below zero, which are written as black.
				cases = []struct {
					inputs       []string
					output       string
					servedOutput string
				}{
					{[]string{"13d22d58fe9d17432757def7ec1cdcb170f07358c6ccaf0a5d4dcfdeec1e95ca", "e14e51433c7ccd5111ee3e176a4da64342f7d24412979eb1faa406836ff39e91"}, "c87e2cd04098645263b865920835b6c6af8fdef3efe07c7c04c159818633b8ec", "c87e2cd04098645263b865920835b6c6af8fdef3efe07c7c04c159818633b8ec"},
					{[]string{"35121e6f6d23f5d51b5438029d637dd3fb43d9efa3d59adc5f12bd7c0059bf78", "e14e51433c7ccd5111ee3e176a4da64342f7d24412979eb1faa406836ff39e91"}, "c87e2cd04098645263b865920835b6c6af8fdef3efe07c7c04c159818633b8ec", "c87e2cd04098645263b865920835b6c6af8fdef3efe07c7c04c159818633b8ec"},
				}
			}
			var wan *WanRuntime
			var wanLibraries []*driver.Library
			t.Cleanup(func() {
				if wan != nil {
					closeFrozenVideo(t, wan.Close, wanLibraries)
				}
			})
			for index, tc := range cases {
				t.Run(fmt.Sprintf("case-%d", index+1), func(t *testing.T) {
					inputs := make([]artifact.Content, len(tc.inputs))
					for index, hash := range tc.inputs {
						id, err := artifact.ParseID("file:sha256:" + hash)
						testcheck.NoError(t, err)
						content, present, err := artifact.ReadContent(t.Context(), reference, id)
						if err != nil || !present {
							t.Fatalf("required input %s: present=%v error=%v", id, present, err)
						}
						testcheck.NoError(t, content.Validate())
						inputs[index] = content
					}
					want, err := os.ReadFile(filepath.Join(root, "assets", tc.output+".gif"))
					testcheck.NoError(t, err)
					if testcheck.Must(artifact.IdentifyBytes(artifact.KindOutput, want))(t).DigestHex() != tc.output {
						t.Fatal("frozen asset file changed")
					}
					executor, err := workflowruntime.NewForProgram(fixture.store, fixture.program)
					testcheck.NoError(t, err)
					values := make(map[recipe.PortName]workflowruntime.Value)
					var workers []*device.Worker
					var libraries []*driver.Library
					var frames, height, width int
					loaded := time.Now()
					if edit {
						var request ReferenceEditRequest
						testcheck.NoError(t, strictjson.DecodeBytes(inputs[0].Data, &request.Condition))
						testcheck.NoError(t, strictjson.DecodeBytes(inputs[1].Data, &request.Source))
						model := testcheck.Must(LoadLiveEditRuntime(t.Context(), fixture.store, fixture.directory, fixture.program, request))(t)
						workers = []*device.Worker{model.runtime.encoder.codec.worker, model.runtime.denoiser.worker, model.runtime.decoder.worker}
						t.Cleanup(func() { closeFrozenVideo(t, model.Close, libraries) })
						testcheck.NoError(t, RegisterLiveEditRuntime(executor, fixture.model, model))
						for index, value := range []any{request.Condition, request.Source} {
							port := fixture.definition.Inputs[index]
							values[port.Name] = workflowruntime.ArtifactValue(port.Data, value, inputs[index])
						}
						frames, height, width = request.Source.Frames, request.Source.Height, request.Source.Width
					} else {
						var request WanRequest
						testcheck.NoError(t, strictjson.DecodeBytes(inputs[0].Data, &request))
						if wan != nil && wan.Reset(t.Context(), request) != nil {
							closeFrozenVideo(t, wan.Close, wanLibraries)
							wan = nil
							wanLibraries = nil
						}
						if wan == nil {
							wan = testcheck.Must(LoadWanRuntime(t.Context(), fixture.store, fixture.directory, fixture.program, request))(t)
						}
						workers = []*device.Worker{wan.generator.denoiser.worker, wan.generator.decoder.worker}
						testcheck.NoError(t, RegisterWanRuntime(executor, fixture.model, wan))
						port := fixture.definition.Inputs[0]
						values[port.Name] = workflowruntime.ArtifactValue(port.Data, request, inputs[0])
						frames, height, width = request.Frames, request.Height, request.Width
					}
					loadWall := time.Since(loaded)
					for _, worker := range workers {
						testcheck.NoError(t, worker.Do(t.Context(), func(state *device.State) error { libraries = append(libraries, state.Driver); return nil }))
					}
					if !edit {
						wanLibraries = libraries
					}
					before := make([]driver.ExecutionStats, len(libraries))
					for index, library := range libraries {
						before[index] = library.ExecutionStats()
					}
					operation, err := workflowruntime.ExecutionID(fixture.definition.ID, t.Name())
					testcheck.NoError(t, err)
					var hostBefore, hostAfter runtime.MemStats
					runtime.ReadMemStats(&hostBefore)
					started := time.Now()
					result, err := executor.ExecuteProgram(t.Context(), t.Name(), operation, nil, fixture.program, values)
					wall := time.Since(started)
					runtime.ReadMemStats(&hostAfter)
					testcheck.NoError(t, err)
					wantInputs := make([]artifact.ID, len(inputs))
					for index, input := range inputs {
						wantInputs[index] = input.Descriptor.ID
					}
					cudnnClip := !edit && index == 2
					wantOutput := cmp.Or(tc.servedOutput, tc.output)
					if result.Run.Outcome != runrecord.OutcomeSucceeded || result.Run.Recipe != fixture.definition.ID || !slices.Equal(result.Run.Inputs, wantInputs) || len(result.Run.Outputs) != 1 || (!cudnnClip && result.Run.Outputs[0].String() != "output:sha256:"+wantOutput) {
						t.Fatalf("frozen lineage changed: %+v", result.Run)
					}
					value, ok := result.Outputs[fixture.definition.Outputs[0].Name].Single()
					if !ok {
						t.Fatal("missing scalar video")
					}
					video, ok := value.Value.(EncodedVideo)
					if !ok || video.Frames != frames || video.Height != height || video.Width != width || video.FPS != fixture.profile.SampleFPS {
						t.Fatal("frozen frame geometry or cadence changed")
					}
					if cudnnClip {
						gotID := testcheck.Must(artifact.IdentifyBytes(artifact.KindOutput, video.Data))(t).DigestHex()
						env := testcheck.Must(latentimage.DetectMOSSNumericEnv(0))(t)
						pinnedByEnv := map[string]string{
							"cublaslt-130800-sm89-114sm": "78aa03441de3d4605642d449e6777a5170bc81b542581baac1f03cdffe3a848f",
						}
						if wantEnv, ok := pinnedByEnv[env.Key()]; ok {
							if gotID != wantEnv || result.Run.Outputs[0].String() != "output:sha256:"+wantEnv {
								t.Fatalf("frozen cuDNN clip exact digest changed for %s: got=%s run=%s want=%s",
									env.Key(), gotID, result.Run.Outputs[0], wantEnv)
							}
						} else if !bytes.Equal(video.Data, want) {
							// The 81-frame clip decodes through cuDNN in FP16 (docs/image_video_validation.json), whose
							// convolution rounding varies across cuDNN versions and GPU architectures and is amplified by
							// per-frame adaptive GIF palette quantization and Floyd-Steinberg dithering (SQA-550).
							requireFrozenCuDNNGIFMatch(t, video.Data, want)
						} else if result.Run.Outputs[0].String() != "output:sha256:"+tc.output {
							t.Fatalf("frozen lineage changed: %+v", result.Run)
						}
					} else if tc.servedOutput == tc.output && !bytes.Equal(video.Data, want) {
						t.Fatal("frozen frame pixels, geometry or cadence changed")
					} else if gotID := testcheck.Must(artifact.IdentifyBytes(artifact.KindOutput, video.Data))(t).DigestHex(); gotID != wantOutput {
						t.Fatalf("frozen output digest changed: got=%s want=%s", gotID, wantOutput)
					}
					// GIF encoding rejects non-finite floats before quantization.
					after := make([]driver.ExecutionStats, len(libraries))
					memory := make([]driver.MemoryStats, len(libraries))
					for index, library := range libraries {
						after[index], memory[index] = library.ExecutionStats(), library.MemoryStats()
						if after[index].KernelLaunches+after[index].GraphLaunches <= before[index].KernelLaunches+before[index].GraphLaunches {
							t.Fatalf("owner %d performed no GPU work", index)
						}
					}
					row, err := json.Marshal(map[string]any{"case": t.Name(), "recipe": fixture.definition.ID, "inputs": wantInputs, "output": result.Run.Outputs[0], "run": result.Run.ID, "frames": frames, "height": height, "width": width, "load_ns": loadWall.Nanoseconds(), "request_ns": wall.Nanoseconds(), "allocated_bytes": hostAfter.TotalAlloc - hostBefore.TotalAlloc, "before": before, "after": after, "owned_memory": memory, "phases": result.NodeWalls, "scope": "Shared GPU correctness. Request includes temporary-store publication, excludes load/close. Owned counters and process allocation deltas are not whole-device measurements. Exact corrected samples preserve original visual limitations."})
					testcheck.NoError(t, err)
					t.Logf("CURRENT_MEDIA %s", row)
				})
			}
		})
	}
}

type frozenVideoFixture struct {
	model      artifact.ID
	store      *overgodb.Store
	directory  string
	definition recipe.Definition
	program    recipe.Program
	profile    Profile
}

func newFrozenVideoFixture(t *testing.T, edit bool) frozenVideoFixture {
	t.Helper()
	wan := testutil.ModelArtifactDir(t, "Wan2.1-T2V-1.3B")
	liveRoots := testcheck.Must(dataroot.Resolve())(t)
	privateRoots, store := overgodbtest.ScratchDataRoot(t, filepath.Dir(liveRoots.Store))
	wan = overgodbtest.StageModel(t, privateRoots, wan)
	directory, inventoryRoot := wan, wan
	files := []modelartifact.FileSpec{
		{Path: filepath.Join(wan, "config.json"), Name: "config", Role: artifact.ComponentConfig},
		{Path: filepath.Join(wan, "diffusion_pytorch_model.safetensors"), Name: "denoiser/weights", Role: artifact.ComponentWeights},
		{Path: filepath.Join(wan, "Wan2.1_VAE.pth"), Name: "vae/weights", Role: artifact.ComponentWeights},
	}
	wantModel, wantRecipe := "7bb7f43a42450222e958436862c219aa87806f0301c457a0d32043da4b46cce1", "bff12bb8946afe0d8ca84d635e0ff275855c94a22a99df91e03d319c32ed54b4"
	if edit {
		directory = overgodbtest.StageModel(t, privateRoots, testutil.ModelArtifactDir(t, "LiveEdit"))
		inventoryRoot = filepath.Dir(directory)
		files = []modelartifact.FileSpec{
			{Path: filepath.Join(directory, "ar-forcing_002000.pt"), Name: "liveedit/weights", Role: artifact.ComponentWeights},
			{Path: filepath.Join(wan, "config.json"), Name: "wan/config", Role: artifact.ComponentConfig},
			{Path: filepath.Join(wan, "diffusion_pytorch_model.safetensors"), Name: "wan/weights", Role: artifact.ComponentWeights},
			{Path: filepath.Join(wan, "Wan2.1_VAE.pth"), Name: "wan/vae", Role: artifact.ComponentWeights},
		}
		wantModel, wantRecipe = "67c7b0c56742b6f7477ec2c414ae8a337ace22e311b4f03f55860916706314df", "7cd66ed08ebee5e566dca3682e7d6d9f0b06f8384f19b1f1dfb416a272126965"
	}
	inventory, err := modelartifact.FromFiles(inventoryRoot, files)
	testcheck.NoError(t, err)
	if inventory.Manifest.ID.String() != "model:sha256:"+wantModel {
		t.Fatal("frozen model changed", inventory.Manifest.ID)
	}
	profile, err := ResolveProfile(wan)
	testcheck.NoError(t, err)
	var definition recipe.Definition
	if edit {
		definition, err = modelrecipe.ReferenceVideoEditDefinition(inventory.Manifest.ID, profile.ID)
	} else {
		definition, err = modelrecipe.GenerationDefinition(modelrecipe.ModuleLatentVideoPrepare, inventory.Manifest.ID, profile.ID)
	}
	testcheck.NoError(t, err)
	if definition.ID.String() != "recipe:sha256:"+wantRecipe {
		t.Fatal("frozen recipe/profile changed", definition.ID)
	}
	program, err := modelrecipe.CompileCapability(definition)
	testcheck.NoError(t, err)
	batch, err := inventory.Batch(t.Name() + "/inventory")
	testcheck.NoError(t, err)
	content, err := profile.Content()
	testcheck.NoError(t, err)
	batch.Contents = append(batch.Contents, content)
	if _, err := artifact.CommitBatch(t.Context(), store, batch); err != nil {
		t.Fatal(err)
	}
	return frozenVideoFixture{model: inventory.Manifest.ID, store: store, directory: directory, definition: definition, program: program, profile: profile}
}

func closeFrozenVideo(t *testing.T, close func(context.Context) error, libraries []*driver.Library) {
	t.Helper()
	testcheck.NoError(t, close(context.WithoutCancel(t.Context())))
	for index, library := range libraries {
		if stats := library.MemoryStats(); stats.CurrentBytes != 0 || stats.Allocations != 0 {
			t.Fatalf("closed owner %d leaked: %+v", index, stats)
		}
	}
	t.Log("resource: task=latent-video state=not_busy scope=owned-session current_bytes=0")
}

// requireFrozenCuDNNGIFMatch verifies a cuDNN-decoded 81-frame GIF clip matches the frozen reference
// across every frame's geometry, cadence, and RGB pixels within the cross-GPU/cuDNN GIF dither bound
// (measured on Linux RTX 4090 D / cuDNN 9.27 vs Windows RTX 3090: mean PSNR 32.51 dB, MAE 2.20 levels).
func requireFrozenCuDNNGIFMatch(t *testing.T, actual, want []byte) {
	t.Helper()
	gotGIF := testcheck.Must(gif.DecodeAll(bytes.NewReader(actual)))(t)
	wantGIF := testcheck.Must(gif.DecodeAll(bytes.NewReader(want)))(t)
	if len(gotGIF.Image) != len(wantGIF.Image) || !slices.Equal(gotGIF.Delay, wantGIF.Delay) {
		t.Fatalf("frozen GIF cadence changed: frames=%d/%d delays match=%v", len(gotGIF.Image), len(wantGIF.Image), slices.Equal(gotGIF.Delay, wantGIF.Delay))
	}
	const (
		minMeanPSNR  = 30.0
		minFramePSNR = 28.0
		maxChannelMA = 3.0
	)
	var totalChannels int64
	var totalAbs float64
	var sumPSNR float64
	leastPSNR := math.Inf(1)
	for frame := range wantGIF.Image {
		gImg, wImg := gotGIF.Image[frame], wantGIF.Image[frame]
		bounds := wImg.Bounds()
		if gImg.Bounds() != bounds {
			t.Fatalf("frozen frame %d bounds changed: got=%v want=%v", frame, gImg.Bounds(), bounds)
		}
		var frameSq float64
		frameChannels := int64(bounds.Dx() * bounds.Dy() * 3)
		for y := bounds.Min.Y; y < bounds.Max.Y; y++ {
			for x := bounds.Min.X; x < bounds.Max.X; x++ {
				g := color.NRGBAModel.Convert(gImg.At(x, y)).(color.NRGBA)
				w := color.NRGBAModel.Convert(wImg.At(x, y)).(color.NRGBA)
				for _, diff := range [3]int{int(g.R) - int(w.R), int(g.G) - int(w.G), int(g.B) - int(w.B)} {
					if diff < 0 {
						diff = -diff
					}
					totalAbs += float64(diff)
					frameSq += float64(diff * diff)
				}
			}
		}
		totalChannels += frameChannels
		psnr := 99.0
		if frameSq > 0 {
			psnr = 10 * math.Log10((255*255)/(frameSq/float64(frameChannels)))
		}
		sumPSNR += psnr
		leastPSNR = min(leastPSNR, psnr)
	}
	meanPSNR := sumPSNR / float64(len(wantGIF.Image))
	mae := totalAbs / float64(totalChannels)
	t.Logf("cuDNN frozen GIF match: frames=%d mean_psnr=%.2fdB min_psnr=%.2fdB mae=%.2f", len(wantGIF.Image), meanPSNR, leastPSNR, mae)
	if meanPSNR < minMeanPSNR || leastPSNR < minFramePSNR || mae > maxChannelMA {
		t.Fatalf("frozen cuDNN clip drifted outside cross-GPU bound: mean_psnr=%.2fdB (want >= %.1f), min_psnr=%.2fdB (want >= %.1f), mae=%.2f (want <= %.1f)",
			meanPSNR, minMeanPSNR, leastPSNR, minFramePSNR, mae, maxChannelMA)
	}
}

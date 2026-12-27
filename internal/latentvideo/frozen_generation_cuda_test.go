//go:build modeltest

package latentvideo

import (
	"bytes"
	"crypto/sha256"
	"encoding/json"
	"errors"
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
	"overgo/internal/capabilityruntime"
	"overgo/internal/cuda/device"
	"overgo/internal/cuda/driver"
	"overgo/internal/dataroot"
	"overgo/internal/devicestats"
	"overgo/internal/discovery"
	"overgo/internal/jsonfile"
	"overgo/internal/mediatest"
	"overgo/internal/modelartifact"
	"overgo/internal/modelrecipe"
	"overgo/internal/overgodb"
	"overgo/internal/overgodbtest"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
	"overgo/internal/sampling"
	"overgo/internal/strictjson"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
	"overgo/internal/workflowruntime"
)

// wanFrozenOwnGeneration is the receipt of Wan2.1's own generation of each frozen Wan request on this card
// (scripts/python_golden_references/wan_frozen_own_generation.py): the frames of each run, kept under the data root's
// references and named by their SHA-256, two passes of the request and one of its noise plan at the next seed.
const wanFrozenOwnGeneration = "fixtures/wan/frozen_own_generation.json"

// frozenOwnGeneration is wanFrozenOwnGeneration: the folder under the data root's references its runs' frames are kept
// in, and each frozen case's request and runs.
type frozenOwnGeneration struct {
	Schema     string          `json:"schema"`
	References string          `json:"references"`
	Cases      []frozenOwnClip `json:"cases"`
}

// frozenOwnClip is one frozen case as Wan's own code ran it: the input and the request it carries, and for each run
// (pass-1 and pass-2 in the repository's bfloat16, float32 with the model held in float32, seed-2 at the plan's next
// seed) the noise seed, the folder of its frames and each frame's SHA-256.
type frozenOwnClip struct {
	Case       string                    `json:"case"`
	Input      string                    `json:"input"`
	Frames     int                       `json:"frames"`
	Width      int                       `json:"width"`
	Height     int                       `json:"height"`
	Steps      int                       `json:"steps"`
	Shift      float64                   `json:"shift"`
	GuideScale float64                   `json:"guide_scale"`
	NoisePlan  sampling.CounterNoisePlan `json:"noise_plan"`
	Runs       []struct {
		Run       string   `json:"run"`
		NoiseSeed uint64   `json:"noise_seed"`
		Folder    string   `json:"folder"`
		Frames    []string `json:"frames"`
	} `json:"runs"`
}

// TestFrozenLatentVideoGeneration runs each frozen request (image_video_protocol) through its recipe. Wan's cases are
// held to Wan2.1's own generation of the request on this card (holdOwnGeneration): the clips the coverage accepted
// predate 835d439d4's BF16 attention and GELU and, for the third, were decoded by sm_86's FP16 cuDNN. LiveEdit's are
// held to the clips the coverage accepted, whose bundles correct GIF cadence and LiveEdit's signed pixel range without
// changing model arithmetic.
func TestFrozenLatentVideoGeneration(t *testing.T) {
	root := testcheck.RepoRoot(t)
	roots := testcheck.Must(dataroot.Resolve())(t)
	var own frozenOwnGeneration
	testcheck.NoError(t, jsonfile.Decode(filepath.Join(root, filepath.FromSlash(wanFrozenOwnGeneration)), &own))
	if own.Schema != "overgo.wan-frozen-own-generation/v1" {
		t.Fatalf("%s schema=%q", wanFrozenOwnGeneration, own.Schema)
	}
	base := stageFrozenWan(t, false)
	for _, edit := range []bool{false, true} {
		name := "Wan2.1-T2V-1.3B"
		if edit {
			name = "LiveEdit"
		}
		t.Run(name, func(t *testing.T) {
			fixture := base.fixture(t, edit)
			cases := []struct {
				inputs []string
				name   string
			}{
				{[]string{"548efce9b4a867734a22f75d4fdb1c00faa9582945fd355f853fdeb71de5ecc9"}, "Wan2.1-T2V-1.3B/video-gen/1"},
				{[]string{"ddb180564d8a0a1fdacff9ce2f3276a3282a00b96af71957eda687646d7b8680"}, "Wan2.1-T2V-1.3B/video-gen/2"},
				{[]string{"364be3ce53202ce6b5be13d1265ff1e909f6c232b1796f06c73d451fad326a72"}, "Wan2.1-T2V-1.3B/video-gen/3"},
			}
			if edit {
				// The editor's request decodes to values below zero, which are written as black.
				cases = []struct {
					inputs []string
					name   string
				}{
					{[]string{"13d22d58fe9d17432757def7ec1cdcb170f07358c6ccaf0a5d4dcfdeec1e95ca", "e14e51433c7ccd5111ee3e176a4da64342f7d24412979eb1faa406836ff39e91"}, "LiveEdit/video-gen/1"},
					{[]string{"35121e6f6d23f5d51b5438029d637dd3fb43d9efa3d59adc5f12bd7c0059bf78", "e14e51433c7ccd5111ee3e176a4da64342f7d24412979eb1faa406836ff39e91"}, "LiveEdit/video-gen/2"},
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
						inputs[index] = mediatest.FrozenInput(t, testcheck.Must(artifact.ParseID("file:sha256:"+hash))(t))
					}
					// LiveEdit's case is held to the clip the coverage accepted for its request (mediatest.AcceptedOutput), bit
					// for bit, and a clip that parts from it fails with the gap.
					var want []byte
					if edit {
						accepted := mediatest.AcceptedOutput(t, tc.name)
						want = testcheck.Must(os.ReadFile(filepath.Join(root, "assets", accepted+".gif")))(t)
						if testcheck.Must(artifact.IdentifyBytes(artifact.KindOutput, want))(t).DigestHex() != accepted {
							t.Fatal("frozen asset file changed")
						}
					}
					executor, err := workflowruntime.NewForProgram(fixture.store, fixture.program)
					testcheck.NoError(t, err)
					values := make(map[recipe.PortName]workflowruntime.Value)
					var workers []*device.Worker
					var libraries []*driver.Library
					var frames, height, width int
					var wanRequest WanRequest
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
						testcheck.NoError(t, strictjson.DecodeBytes(inputs[0].Data, &wanRequest))
						request := wanRequest
						if wan != nil {
							// A request of another checkpoint variant, geometry or attention needs a runtime loaded for it
							// (WanRuntime.Reset, capabilityruntime.ErrResidentRefuses); any other refusal is a failure.
							if err := wan.Reset(request); err != nil {
								if !errors.Is(err, capabilityruntime.ErrResidentRefuses) {
									t.Fatalf("the resident Wan runtime refused a request it should take: %v", err)
								}
								closeFrozenVideo(t, wan.Close, wanLibraries)
								wan = nil
								wanLibraries = nil
							}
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
					before := make([]devicestats.ExecutionStats, len(libraries))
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
					checking := time.Now()
					wantInputs := make([]artifact.ID, len(inputs))
					for index, input := range inputs {
						wantInputs[index] = input.Descriptor.ID
					}
					value, ok := result.Outputs[fixture.definition.Outputs[0].Name].Single()
					if !ok {
						t.Fatal("missing scalar video")
					}
					video, ok := value.Value.(EncodedVideo)
					if !ok || video.Frames != frames || video.Height != height || video.Width != width || video.FPS != fixture.profile.SampleFPS {
						t.Fatal("frozen frame geometry or cadence changed")
					}
					gotID := testcheck.Must(artifact.IdentifyBytes(artifact.KindOutput, video.Data))(t).DigestHex()
					if result.Run.Outcome != runrecord.OutcomeSucceeded || result.Run.Recipe != fixture.definition.ID || !slices.Equal(result.Run.Inputs, wantInputs) || len(result.Run.Outputs) != 1 || result.Run.Outputs[0].String() != "output:sha256:"+gotID {
						t.Fatalf("frozen lineage changed: %+v", result.Run)
					}
					if edit && !bytes.Equal(video.Data, want) {
						t.Errorf("the clip hashes %s and parts from the accepted clip %s: %s", gotID, tc.name, frozenClipGap(video.Data, want))
					}
					// GIF encoding rejects non-finite floats before quantization.
					after := make([]devicestats.ExecutionStats, len(libraries))
					memory := make([]devicestats.MemoryStats, len(libraries))
					for index, library := range libraries {
						after[index], memory[index] = library.ExecutionStats(), library.MemoryStats()
						if after[index].KernelLaunches+after[index].GraphLaunches <= before[index].KernelLaunches+before[index].GraphLaunches {
							t.Fatalf("owner %d performed no GPU work", index)
						}
					}
					row, err := json.Marshal(map[string]any{"case": t.Name(), "recipe": fixture.definition.ID, "inputs": wantInputs, "output": result.Run.Outputs[0], "run": result.Run.ID, "frames": frames, "height": height, "width": width, "load_ns": loadWall.Nanoseconds(), "request_ns": wall.Nanoseconds(), "allocated_bytes": hostAfter.TotalAlloc - hostBefore.TotalAlloc, "before": before, "after": after, "owned_memory": memory, "phases": result.NodeWalls, "scope": "Shared GPU correctness. Request includes temporary-store publication, excludes load/close. Owned counters and process allocation deltas are not whole-device measurements. Exact corrected samples preserve original visual limitations."})
					testcheck.NoError(t, err)
					t.Logf("CURRENT_MEDIA %s", row)
					if !edit {
						holdOwnGeneration(t, roots, own, tc.name, wantInputs[0], wanRequest, video.Data, gotID)
					}
					t.Logf("check=%s process_peak_bytes=%d", time.Since(checking), driver.ProcessPeakBytes())
				})
			}
		})
	}
}

// holdOwnGeneration holds the clip a frozen Wan request (name, its input and request) drew, whose output digest is
// digest, to its pin: its parity is its frames' agreement with Wan2.1's own pass-1 clip of the request
// (wanFrozenOwnGeneration), the least frame's over testutil.DefaultFloorSquare-pixel squares, at least the floor the
// reference's own spread gives (testutil.FloorFromSpread): halfway between how far the reference moves at one seed (the
// lesser of its second pass's and its float32 run's agreement with pass-1: its run-to-run spread and its own rounding's)
// and how far another seed stands (seed-2). Wan2.1 runs bit for bit again, so its rounding is the spread at one seed
// that is read; FloorFromSpread's margin for a spread of none is never reached.
func holdOwnGeneration(t *testing.T, roots dataroot.Roots, own frozenOwnGeneration, name string, input artifact.ID, request WanRequest, clip []byte, digest string) {
	t.Helper()
	at := slices.IndexFunc(own.Cases, func(held frozenOwnClip) bool { return held.Case == name })
	if at < 0 {
		t.Fatalf("%s holds no clip of %s", wanFrozenOwnGeneration, name)
	}
	held := own.Cases[at]
	if held.Input != input.String() || held.Frames != request.Frames || held.Width != request.Width || held.Height != request.Height ||
		held.Steps != request.Steps || held.Shift != request.Shift || held.GuideScale != request.GuideScale || held.NoisePlan != request.Noise ||
		request.Sampler != "" || request.Schedule != "" {
		t.Fatalf("%s holds Wan's own clip of %s, %d frames of %dx%d, %d steps, shift %g, guidance %g, noise %+v; the case runs %s, %d frames of %dx%d, %d steps, shift %g, guidance %g, noise %+v, sampler %q on %q",
			wanFrozenOwnGeneration, held.Input, held.Frames, held.Width, held.Height, held.Steps, held.Shift, held.GuideScale, held.NoisePlan,
			input, request.Frames, request.Width, request.Height, request.Steps, request.Shift, request.GuideScale, request.Noise, request.Sampler, request.Schedule)
	}
	runs := make(map[string]testutil.ClipMeans, len(held.Runs))
	for i, run := range held.Runs {
		frames := make([][]byte, len(run.Frames))
		for index, sum := range run.Frames {
			path := roots.References(filepath.FromSlash(own.References), filepath.FromSlash(run.Folder), fmt.Sprintf("%03d.png", index))
			frames[index] = testcheck.Must(os.ReadFile(path))(t)
			if got := fmt.Sprintf("%x", sha256.Sum256(frames[index])); got != sum {
				t.Fatalf("%s hashes %s; %s names %s", path, got, wanFrozenOwnGeneration, sum)
			}
		}
		// Verify every file in both passes, but decode identical PNGs once.
		first := held.Runs[0]
		if i > 0 && slices.Equal(run.Frames, first.Frames) {
			runs[run.Run] = runs[first.Run]
		} else {
			runs[run.Run] = testcheck.Must(testutil.PNGClip(frames))(t)
		}
	}
	decoded := testcheck.Must(gif.DecodeAll(bytes.NewReader(clip)))(t)
	var served testutil.ClipMeans
	for _, frame := range decoded.Image {
		served.Add(frame)
	}
	samePass, _, err := runs["pass-2"].Decibels(runs["pass-1"])
	testcheck.NoError(t, err)
	rounding, _, err := runs["float32"].Decibels(runs["pass-1"])
	testcheck.NoError(t, err)
	otherSeed, _, err := runs["seed-2"].Decibels(runs["pass-1"])
	testcheck.NoError(t, err)
	floor := testcheck.Must(testutil.FloorFromSpread(min(samePass, rounding), otherSeed))(t)
	got, perFrame, err := served.Decibels(runs["pass-1"])
	testcheck.NoError(t, err)
	againstFloat32, _, err := served.Decibels(runs["float32"])
	testcheck.NoError(t, err)
	gap := fmt.Sprintf("%d frames, the least at %.2f dB and the first at %.2f dB over %d-pixel squares (%.2f dB from its float32 run), the floor %.2f dB from Wan's own second pass (%.2f dB), its float32 run (%.2f dB) and its plan's next seed (%.2f dB)",
		len(served), got, perFrame[0], testutil.DefaultFloorSquare, againstFloat32, floor, samePass, rounding, otherSeed)
	t.Logf("%s against Wan2.1's own clip of its request: %s", name, gap)
	if got < floor {
		t.Errorf("%s parts from Wan2.1's own clip of its request: %s", name, gap)
	}
	mediatest.HoldExactPin(t, "docs/verification/exact-pins/latentvideo.json", "latentvideo/"+t.Name(), digest, mediatest.NumericalInputs{}, func() mediatest.Parity {
		return mediatest.Parity{Reference: "Wan2.1's own generation of the request on this card (fixtures/wan/frozen_own_generation.json), its pass-1 frames", Gap: gap, Holds: !t.Failed()}
	})
}

type frozenVideoFixture struct {
	model      artifact.ID
	store      *overgodb.Store
	directory  string
	definition recipe.Definition
	program    recipe.Program
	profile    Profile
}

// Both frozen recipes read the same three Wan files. Only the attention
// comparison starts from a prompt and needs the tokenizer and UMT5.
type frozenWanBase struct {
	wan   string
	store *overgodb.Store
	memo  *discovery.Memo
}

func stageFrozenWan(t *testing.T, prompt bool) frozenWanBase {
	t.Helper()
	started := time.Now()
	source := testutil.ModelArtifactDir(t, wanBaseDirectory)
	liveRoots := testcheck.Must(dataroot.Resolve())(t)
	privateRoots, store := overgodbtest.ScratchDataRoot(t, filepath.Dir(liveRoots.Store))
	wan := filepath.Join(privateRoots.Models, wanBaseDirectory)
	for _, name := range []string{"config.json", "diffusion_pytorch_model.safetensors", "Wan2.1_VAE.pth"} {
		overgodbtest.StageFile(t, filepath.Join(wan, name), filepath.Join(source, name))
	}
	if prompt {
		for _, path := range testcheck.Must(TextPipelineFiles(source))(t) {
			name := testcheck.Must(filepath.Rel(source, path))(t)
			overgodbtest.StageFile(t, filepath.Join(wan, name), path)
		}
	}
	t.Logf("stage Wan files=%s", time.Since(started))
	return frozenWanBase{wan, store, discovery.NewMemo()}
}

func (base frozenWanBase) fixture(t *testing.T, edit bool) frozenVideoFixture {
	t.Helper()
	started := time.Now()
	wan, store := base.wan, base.store
	directory, inventoryRoot := wan, wan
	files := []modelartifact.FileSpec{
		{Path: filepath.Join(wan, "config.json"), Name: "config", Role: artifact.ComponentConfig},
		{Path: filepath.Join(wan, "diffusion_pytorch_model.safetensors"), Name: "denoiser/weights", Role: artifact.ComponentWeights},
		{Path: filepath.Join(wan, "Wan2.1_VAE.pth"), Name: "vae/weights", Role: artifact.ComponentWeights},
	}
	wantModel, wantRecipe := "7bb7f43a42450222e958436862c219aa87806f0301c457a0d32043da4b46cce1", "bff12bb8946afe0d8ca84d635e0ff275855c94a22a99df91e03d319c32ed54b4"
	if edit {
		directory = filepath.Join(filepath.Dir(wan), "LiveEdit")
		overgodbtest.StageFile(t, filepath.Join(directory, liveEditCheckpoint), filepath.Join(testutil.ModelArtifactDir(t, "LiveEdit"), liveEditCheckpoint))
		inventoryRoot = filepath.Dir(directory)
		files = []modelartifact.FileSpec{
			{Path: filepath.Join(directory, liveEditCheckpoint), Name: "liveedit/weights", Role: artifact.ComponentWeights},
			{Path: filepath.Join(wan, "config.json"), Name: "wan/config", Role: artifact.ComponentConfig},
			{Path: filepath.Join(wan, "diffusion_pytorch_model.safetensors"), Name: "wan/weights", Role: artifact.ComponentWeights},
			{Path: filepath.Join(wan, "Wan2.1_VAE.pth"), Name: "wan/vae", Role: artifact.ComponentWeights},
		}
		wantModel, wantRecipe = "67c7b0c56742b6f7477ec2c414ae8a337ace22e311b4f03f55860916706314df", "7cd66ed08ebee5e566dca3682e7d6d9f0b06f8384f19b1f1dfb416a272126965"
	}
	inventory, err := modelartifact.FromFiles(t.Context(), inventoryRoot, files, base.memo.Identify)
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
	t.Logf("fixture=%s", time.Since(started))
	return frozenVideoFixture{model: inventory.Manifest.ID, store: store, directory: directory, definition: definition, program: program, profile: profile}
}

func closeFrozenVideo(t *testing.T, close func() error, libraries []*driver.Library) {
	t.Helper()
	testcheck.NoError(t, close())
	for index, library := range libraries {
		if stats := library.MemoryStats(); stats.CurrentBytes != 0 || stats.Allocations != 0 {
			t.Fatalf("closed owner %d leaked: %+v", index, stats)
		}
	}
	t.Log("resource: task=latent-video state=not_busy scope=owned-session current_bytes=0")
}

// frozenClipGap says how a GIF clip parts from the accepted one: its frames and cadence, or each frame's RGB PSNR and
// the clip's mean absolute channel difference. It measures the gap a failure names, and bounds nothing.
func frozenClipGap(actual, want []byte) string {
	gotGIF, gotErr := gif.DecodeAll(bytes.NewReader(actual))
	wantGIF, wantErr := gif.DecodeAll(bytes.NewReader(want))
	if err := errors.Join(gotErr, wantErr); err != nil {
		return fmt.Sprintf("the clips do not decode: %v", err)
	}
	if len(gotGIF.Image) != len(wantGIF.Image) || !slices.Equal(gotGIF.Delay, wantGIF.Delay) {
		return fmt.Sprintf("its cadence differs: %d frames against %d, delays equal %v", len(gotGIF.Image), len(wantGIF.Image), slices.Equal(gotGIF.Delay, wantGIF.Delay))
	}
	var totalChannels int64
	var totalAbs, sumPSNR float64
	leastPSNR := math.Inf(1)
	for frame := range wantGIF.Image {
		gImg, wImg := gotGIF.Image[frame], wantGIF.Image[frame]
		bounds := wImg.Bounds()
		if gImg.Bounds() != bounds {
			return fmt.Sprintf("frame %d's bounds differ: %v against %v", frame, gImg.Bounds(), bounds)
		}
		var frameSq float64
		frameChannels := int64(bounds.Dx() * bounds.Dy() * 3)
		for y := bounds.Min.Y; y < bounds.Max.Y; y++ {
			for x := bounds.Min.X; x < bounds.Max.X; x++ {
				g := color.NRGBAModel.Convert(gImg.At(x, y)).(color.NRGBA)
				w := color.NRGBAModel.Convert(wImg.At(x, y)).(color.NRGBA)
				for _, diff := range [3]int{int(g.R) - int(w.R), int(g.G) - int(w.G), int(g.B) - int(w.B)} {
					totalAbs += math.Abs(float64(diff))
					frameSq += float64(diff * diff)
				}
			}
		}
		totalChannels += frameChannels
		psnr := 99.0 // an equal frame
		if frameSq > 0 {
			psnr = 10 * math.Log10((255*255)/(frameSq/float64(frameChannels)))
		}
		sumPSNR += psnr
		leastPSNR = min(leastPSNR, psnr)
	}
	return fmt.Sprintf("%d frames at mean PSNR %.2f dB, least %.2f dB, mean channel difference %.2f levels",
		len(wantGIF.Image), sumPSNR/float64(len(wantGIF.Image)), leastPSNR, totalAbs/float64(totalChannels))
}

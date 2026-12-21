//go:build modeltest

package sensenovarecipe

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"testing"
	"time"

	"overgo/internal/cuda/device"
	"overgo/internal/cuda/executor"
	"overgo/internal/jsonfile"
	"overgo/internal/media"
	"overgo/internal/mediatest"
	"overgo/internal/routedlm"
	"overgo/internal/safetensors"
	"overgo/internal/tensor/dtype"
	"overgo/internal/testcheck"
	"overgo/internal/torchrng"
)

type generationAdaptiveLayer struct {
	Conditional, Unconditional []float32
}

type generationAdaptiveOracle struct {
	Schema string                             `json:"schema"`
	Layers map[string]generationAdaptiveLayer `json:"layers"`
	Step0  struct {
		ConditionalBoundary   []float32 `json:"conditional_boundary"`
		UnconditionalBoundary []float32 `json:"unconditional_boundary"`
		GuidedVelocity        []float32 `json:"guided_velocity"`
		NextZ                 []float32 `json:"next_z"`
	} `json:"step0"`
	Performance struct {
		AdaptiveMatchedWallSeconds   float64 `json:"adaptive_matched_wall_seconds"`
		OvergoColdBodyMaxSeconds     float64 `json:"overgo_cold_body_max_seconds"`
		OvergoReusableBodyMaxSeconds float64 `json:"overgo_reusable_body_max_seconds"`
	} `json:"performance"`
}

func TestSenseNovaGenerationLeadership(t *testing.T) {
	var oracle generationLeadershipOracle
	testcheck.NoError(t, jsonfile.Decode(senseNovaGenerationGold, &oracle))
	if oracle.Schema != "overgo.sensenova-generation-native/v1" || len(oracle.Steps) != oracle.Request.Steps {
		t.Fatalf("generation oracle schema=%q steps=%d", oracle.Schema, len(oracle.Steps))
	}
	checkGenerationSource(t, oracle.Source)
	var adaptive generationAdaptiveOracle
	testcheck.NoError(t, jsonfile.Decode(filepath.Join("..", "..", filepath.FromSlash("fixtures/sensenova/generation_body_adaptive.json")), &adaptive))
	if adaptive.Schema != "overgo.sensenova-generation-adaptive/v1" {
		t.Fatalf("adaptive generation schema=%q", adaptive.Schema)
	}
	if adaptive.Performance.AdaptiveMatchedWallSeconds <= 0 || adaptive.Performance.OvergoColdBodyMaxSeconds <= 0 ||
		adaptive.Performance.OvergoReusableBodyMaxSeconds <= 0 {
		t.Fatal("SenseNova lifecycle performance envelope is incomplete")
	}
	var prefixGold prefixOracle
	testcheck.NoError(t, jsonfile.Decode(filepath.Join("..", "..", filepath.FromSlash("fixtures/sensenova/prefix_oracle.json")), &prefixGold))
	binding := routedlm.SenseNovaBinding()
	flowBinding := testcheck.Must(routedlm.InspectFlowProfile(senseNovaModelDir(t)))(t)
	cfg := testcheck.Must(routedlm.LoadConfig(senseNovaModelDir(t), binding))(t)
	flowCfg := testcheck.Must(routedlm.LoadFlowConfig(senseNovaModelDir(t)))(t)
	source := testcheck.Must(safetensors.OpenSource(senseNovaModelDir(t)))(t)
	defer source.Close()
	rope := testcheck.Must(routedlm.CompileRopePlan(source, cfg, binding))(t)
	flow := testcheck.Must(routedlm.CompileFlowPlan(source, cfg, flowCfg, flowBinding))(t)
	image := testcheck.Must(flow.ImagePlan(oracle.Request.Width, oracle.Request.Height))(t)
	vision := testcheck.Must(routedlm.LoadVisionEmbedderWeights(source, flowBinding.GenerationVisionPrefix, flow))(t)
	flowTerminal := testcheck.Must(routedlm.LoadFlowTerminalWeights(source, flow, flowBinding))(t)
	terminal := testcheck.Must(routedlm.LoadTerminalWeights(source, cfg, binding))(t)
	worker := testcheck.Must(device.New(0))(t)
	defer worker.Close()
	cuda := testcheck.Must(executor.NewWithWorker(worker))(t)
	defer cuda.Close()
	started := time.Now()
	prefixNames := []string{"conditional", "unconditional"}
	prefixIDs := [][]int{oracle.TextInputs.Conditional, oracle.TextInputs.Unconditional}
	for index, name := range prefixNames {
		gold := prefixGold.Branches[name]
		if len(prefixIDs[index]) != gold.IDElements || intSHA256(prefixIDs[index]) != gold.IDSHA || gold.ImageTime != len(prefixIDs[index]) {
			t.Fatalf("%s input identity differs", name)
		}
	}
	// Both branches' weights resident, as a generator keeps them where the card holds them: the products are those of a
	// request that reads and uploads its own.
	var resident [2]*routedlm.DeviceBranchWeights
	for branch := range resident {
		resident[branch] = testcheck.Must(routedlm.NewDeviceBranchWeights(t.Context(), worker, source, cfg, binding, branch))(t)
		defer resident[branch].Close(t.Context())
	}
	prefixes, prefixStats, err := routedlm.RunDevicePrefixStacks(
		t.Context(), worker, cuda, source, cfg, binding, rope, resident[0],
		nil,
		routedlm.DevicePrefixInput{TokenIDs: prefixIDs[0], ImageTime: len(prefixIDs[0])},
		routedlm.DevicePrefixInput{TokenIDs: prefixIDs[1], ImageTime: len(prefixIDs[1])},
	)
	testcheck.NoError(t, err)
	conditional, unconditional := prefixes[0], prefixes[1]
	t.Logf("SenseNova shared prefix stream: layers=%d branches=%d wall=%.3fs", prefixStats.Layers, prefixStats.Branches, prefixStats.Wall.Seconds())
	generation := testcheck.Must(routedlm.NewDeviceGenerationSession(
		t.Context(), worker, cuda, source, cfg, binding, rope, resident[1], image, conditional, unconditional,
	))(t)
	defer generation.Close(t.Context())
	sessionStats := generation.SetupStats
	t.Logf("SenseNova retained generation session: graphs=%d setup=%.3fs prefix=%.3fGiB",
		sessionStats.Graphs, sessionStats.SetupWall.Seconds(), float64(sessionStats.PrefixBytes)/(1<<30))
	flowSession := testcheck.Must(routedlm.NewDeviceFlowPeripheralSession(
		t.Context(), worker, cuda, flow, image, vision, flowTerminal, terminal.FinalNorm[1], cfg.RMSNormEps,
	))(t)
	defer flowSession.Close(t.Context())
	var z []float32
	err = worker.Do(t.Context(), func(state *device.State) error {
		stream := torchrng.NewStream(oracle.Request.Seed)
		defer stream.Close(state)
		z, err = routedlm.SeededFlowLatent(stream, state, flow, image)
		return err
	})
	testcheck.NoError(t, err)
	var finalLatent string
	for stepIndex, want := range oracle.Steps {
		zFloor := 0.999
		if stepIndex == 0 {
			zFloor = 0.999999
		}
		checkGenerationSample(t, "z", z, want.Z, zFloor)
		planar := testcheck.Must(media.UnpackPlanar(z, flow.VisionChannels, image.TokenHeight, image.TokenWidth, image.TokenPatch, media.PatchChannelsLast))(t)
		hidden := testcheck.Must(flowSession.VisionEmbedTokens(t.Context(), planar))(t)
		condition := testcheck.Must(routedlm.FlowConditionRow(flowTerminal, flow, want.Timestep, flow.NormalizedNoiseScale(image.NoiseScale)))(t)
		testcheck.NoError(t, routedlm.AddConditionRows(hidden, condition))
		observedLayers := []int(nil)
		if stepIndex == 0 {
			observedLayers = []int{0, 20, 41}
		}
		branches, stats, err := generation.Run(
			t.Context(), hidden, observedLayers,
			func(branch, layer int, hidden []float32) {
				gold := adaptive.Layers[fmt.Sprint(layer)]
				values := gold.Conditional
				if branch == 1 {
					values = gold.Unconditional
				}
				checkAdaptiveValues(t, fmt.Sprintf("body branch=%d layer=%d", branch, layer), hidden, values)
			},
		)
		testcheck.NoError(t, err)
		limit := adaptive.Performance.OvergoColdBodyMaxSeconds
		lifecycle := "cold"
		if stepIndex > 0 {
			limit = adaptive.Performance.OvergoReusableBodyMaxSeconds
			lifecycle = "warm"
		}
		if stats.Wall.Seconds() > limit {
			t.Fatalf("SenseNova %s body wall=%.3fs exceeds ratchet %.3fs (adaptive %.3fs)", lifecycle, stats.Wall.Seconds(), limit, adaptive.Performance.AdaptiveMatchedWallSeconds)
		}
		final := make([][]float32, len(branches))
		for index := range branches {
			final[index] = testcheck.Must(generationFinalHidden(branches[index], terminal.FinalNorm[1], image.Tokens, cfg.HiddenSize, cfg.RMSNormEps))(t)
		}
		if stepIndex == 0 {
			checkAdaptiveValues(t, "conditional boundary", final[0], adaptive.Step0.ConditionalBoundary)
			checkAdaptiveValues(t, "unconditional boundary", final[1], adaptive.Step0.UnconditionalBoundary)
		}
		checkGenerationSample(t, "conditional boundary native", final[0], want.ConditionalBoundary, 0.999)
		checkGenerationSample(t, "unconditional boundary native", final[1], want.UnconditionalBoundary, 0.999)
		velocities := make([][]float32, len(final))
		for index := range final {
			velocities[index] = testcheck.Must(routedlm.FlowHeadVelocity(flowTerminal.Head, flow, final[index], z, want.Timestep))(t)
		}
		guided := testcheck.Must(routedlm.GuidedFlowVelocity(velocities, []float32{oracle.Request.CFGScale, 1 - oracle.Request.CFGScale}))(t)
		if stepIndex == 0 {
			checkAdaptiveValues(t, "guided velocity", guided, adaptive.Step0.GuidedVelocity)
		}
		checkGenerationSample(t, "guided velocity native", guided, want.GuidedVelocity, 0.995)
		testcheck.NoError(t, routedlm.FlowEulerStep(z, guided, float32(want.NextTimestep-want.Timestep)))
		if stepIndex == 0 {
			checkAdaptiveValues(t, "next z", z, adaptive.Step0.NextZ)
		}
		finalLatent = checkGenerationSample(t, "next z native", z, want.NextZ, nativeNextLatentFloor)
		lifecycle = "cold-body"
		if stepIndex > 0 {
			lifecycle = "warm-body"
		}
		t.Logf("SenseNova neutral generation step=%d lifecycle=%s layers=%d branches=%d body=%.3fs htod=%d dtoh=%d",
			stepIndex, lifecycle, stats.Layers, stats.Branches, stats.Wall.Seconds(), stats.HostToDevice, stats.DeviceToHost)
	}
	generated := testcheck.Must(DecodeGeneratedImage(z, flow, image))(t)
	if generated.Width != oracle.Request.Width || generated.Height != oracle.Request.Height ||
		generated.Channels != 3 || len(generated.Data) == 0 {
		t.Fatalf("SenseNova generated image = %+v", generated)
	}
	hash := senseNovaPicture(t, generated.Data)
	// The picture's parity is the run's own: every probe of upstream's native trajectory and the adaptive body above
	// held its floor, or the run would not be here.
	mediatest.HoldExactPin(t, "docs/verification/exact-pins/sensenovarecipe.json", "sensenovarecipe/TestSenseNovaGenerationLeadership/terminal", hash, mediatest.NumericalInputs{}, func() mediatest.Parity {
		return mediatest.Parity{Reference: "upstream SenseNova's native probes (fixtures/sensenova/generation_native_256.json) and the adaptive body's " +
			"(fixtures/sensenova/generation_body_adaptive.json)", Gap: "every probe within its floor, the final latent's " + finalLatent, Holds: !t.Failed()}
	})
	t.Logf("SenseNova terminal PNG: bytes=%d sha256=%s range=[%g,%g]",
		len(generated.Data), hash, generated.Minimum, generated.Maximum)
	memory := testcheck.Must(worker.MemoryStats())(t)
	t.Logf("SenseNova neutral generation leadership: steps=%d wall=%.3fs peak=%.3fGiB", len(oracle.Steps), time.Since(started).Seconds(), float64(memory.PeakBytes)/(1<<30))
}

// nativeNextLatentFloor is the cosine a step's next latent holds to upstream's native trajectory's at its probes.
const nativeNextLatentFloor = 0.998

// checkGenerationSample holds got to upstream's probes of it (want), their cosine at least floor and every value
// finite, and says the cosine and the largest difference at a probe.
func checkGenerationSample(t testing.TB, name string, got []float32, want generationSample, floor float64) string {
	t.Helper()
	if len(got) != want.Elements || len(want.Indices) != len(want.Values) || len(want.Indices) == 0 {
		t.Fatalf("%s invalid elements/probes got=%d want=%d", name, len(got), want.Elements)
	}
	dot, gotNorm, wantNorm, worst := 0.0, 0.0, 0.0, 0.0
	for probe, index := range want.Indices {
		gotValue, wantValue := float64(got[index]), float64(want.Values[probe])
		dot += gotValue * wantValue
		gotNorm += gotValue * gotValue
		wantNorm += wantValue * wantValue
		worst = max(worst, math.Abs(gotValue-wantValue))
	}
	cosine := dot / math.Sqrt(gotNorm*wantNorm)
	if cosine < floor {
		gotValues := make([]float32, len(want.Indices))
		for probe, index := range want.Indices {
			gotValues[probe] = got[index]
		}
		t.Fatalf("%s cosine=%.9f floor=%.9f worst=%.3e got=%v want=%v", name, cosine, floor, worst, gotValues, want.Values)
	}
	for index, value := range got {
		if math.IsNaN(float64(value)) || math.IsInf(float64(value), 0) {
			t.Fatalf("%s value[%d]=%g", name, index, value)
		}
	}
	t.Logf("%s probes=%d cosine=%.9f worst=%.3e", name, len(want.Indices), cosine, worst)
	return fmt.Sprintf("%d probes at cosine %.9f, the largest difference %.3e", len(want.Indices), cosine, worst)
}

// checkGenerationSource holds the model's files and the upstream code beside it to those a native trajectory was
// captured from (source).
func checkGenerationSource(t testing.TB, source generationSource) {
	t.Helper()
	checks := map[string]string{
		filepath.Join(senseNovaModelDir(t), "config.json"):                        source.ConfigSHA,
		filepath.Join(senseNovaModelDir(t), "model.safetensors.index.json"):       source.TensorIndexSHA,
		filepath.Join(senseNovaModelDir(t), "SenseNova-U1", source.InferencePath): source.InferenceSHA,
		filepath.Join(senseNovaModelDir(t), "SenseNova-U1", source.ModelingPath):  source.ModelingSHA,
	}
	for path, want := range checks {
		file := testcheck.Must(os.Open(path))(t)
		hash := sha256.New()
		_, copyErr := io.Copy(hash, file)
		closeErr := file.Close()
		if copyErr != nil {
			t.Fatal(copyErr)
		}
		if closeErr != nil {
			t.Fatal(closeErr)
		}
		if got := hex.EncodeToString(hash.Sum(nil)); got != want {
			t.Fatalf("generation source %s sha256=%s want %s", path, got, want)
		}
	}
}

func checkAdaptiveValues(t *testing.T, name string, got, want []float32) {
	t.Helper()
	if len(got) == 0 || len(want) == 0 {
		t.Fatalf("%s empty adaptive comparison", name)
	}
	samples := make([]float32, len(want))
	for index := range samples {
		samples[index] = got[index*(len(got)-1)/(len(samples)-1)]
	}
	dot, gotNorm, wantNorm, worst := 0.0, 0.0, 0.0, 0.0
	for index := range samples {
		g, w := float64(samples[index]), float64(want[index])
		dot += g * w
		gotNorm += g * g
		wantNorm += w * w
		worst = max(worst, math.Abs(g-w))
	}
	cosine := dot / math.Sqrt(gotNorm*wantNorm)
	const floor = 1 - 8.0/256
	if cosine < floor {
		t.Fatalf("%s adaptive cosine=%.9f floor=%.9f got=%v want=%v", name, cosine, floor, samples, want)
	}
	t.Logf("%s adaptive probes=%d cosine=%.9f worst=%.3e", name, len(samples), cosine, worst)
}

func generationFinalHidden(hidden, weight []float32, rows, dim int, eps float64) ([]float32, error) {
	if rows <= 0 || dim <= 0 || len(hidden) != rows*dim || len(weight) != dim || eps <= 0 {
		return nil, fmt.Errorf("generation terminal: invalid shape")
	}
	out := make([]float32, len(hidden))
	for row := range rows {
		base := row * dim
		var sum float64
		for _, value := range hidden[base : base+dim] {
			sum += float64(value) * float64(value)
		}
		inv := 1 / math.Sqrt(sum/float64(dim)+eps)
		for column := range dim {
			normalized := dtype.RoundBF16(float32(float64(hidden[base+column]) * inv))
			out[base+column] = dtype.RoundBF16(normalized * weight[column])
		}
	}
	return out, nil
}

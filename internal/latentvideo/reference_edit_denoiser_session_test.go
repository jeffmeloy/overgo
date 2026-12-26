//go:build modeltest

package latentvideo

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"testing"
	"time"

	"overgo/internal/cuda/device"
	"overgo/internal/cuda/executor"
	"overgo/internal/dataroot"
	"overgo/internal/pytorchzip"
	"overgo/internal/sampling"
	"overgo/internal/testcheck"
)

func retainedEditFixture(t *testing.T) (referenceEditCheckpoint, DenoiserConfig, []float32, string) {
	t.Helper()
	roots := testcheck.Must(dataroot.Resolve())(t)
	dir := roots.ResolveModelPath("Wan2.1-T2V-1.3B")
	if _, err := os.Stat(filepath.Join(dir, "config.json")); os.IsNotExist(err) {
		t.Fatalf("UNAVAILABLE: Wan denoiser config: %v", err)
	}
	base := testcheck.Must(LoadDenoiserConfig(dir, referenceDenoiserPolicy))(t)
	checkpoint := testcheck.Must(CompileReferenceEditCheckpoint(
		filepath.Join(filepath.Dir(dir), "LiveEdit", "ar-forcing_002000.pt"), base,
	))(t)
	text := readRetainedDenoiserF32(t, testcheck.FixturePath(t, "fixtures/wan/raw/g1_cond_context.f32le"), base.TextLen*base.Dim)
	return checkpoint, base, text, roots.Models
}

func editDenoiser(t *testing.T, checkpoint referenceEditCheckpoint, geometry LatentGeometry, layers, local, total int, text []float32) *referenceEditDenoiserCUDASession {
	t.Helper()
	session := testcheck.Must(newReferenceEditDenoiserCUDASession(t.Context(), checkpoint, geometry, layers, geometry.LatentFrames, local, total, 0, sampling.NormalizedAttention{}))(t)
	t.Cleanup(func() { testcheck.NoError(t, session.Close()) })
	testcheck.NoError(t, session.projectContexts(t.Context(), text, nil))
	return session
}

func TestLiveEditRetainedDenoiser(t *testing.T) {
	checkpoint, base, text, models := retainedEditFixture(t)
	source := encodeRetainedDenoiserSource(t, models)
	current := loadRetainedDenoiserCurrent(t)
	geometry := LatentGeometry{
		Channels: 2 * base.InDim, LatentFrames: 1, LatentHeight: 2, LatentWidth: 4,
		Grid: [3]int{1, 1, 2}, Seq: 2,
	}
	started := time.Now()
	session := editDenoiser(t, checkpoint, geometry, 2, 1, 2, text)
	headE, blockE, err := CompileTimestepConditioning([]float64{900}, session.cold.timestepWeights)
	testcheck.NoError(t, err)
	var outputs [][]float32
	for frame := range 2 {
		combined := retainedDenoiserChunk(current, source, frame)
		patches := testcheck.Must(session.cold.PatchifyLatent(combined))(t)
		output := testcheck.Must(session.RunChunk(t.Context(), patches, blockE, headE, frame, true))(t)
		outputs = append(outputs, output)
	}
	stats := session.Stats()
	memory := testcheck.Must(session.MemoryStats())(t)
	execution := testcheck.Must(session.ExecutionStats())(t)
	if stats.Layers != 2 || stats.Runs != 2 || stats.ContextProjections != 1 || stats.HistoryTokens != geometry.Seq || stats.WeightBytes == 0 {
		t.Fatalf("retained denoiser stats=%+v", stats)
	}
	if session.historyProgram != session.warm[1] || session.historyFrames != 2 {
		t.Fatal("second chunk did not execute through the retained-history graph")
	}
	for _, output := range outputs {
		var energy float64
		for _, value := range output {
			if math.IsNaN(float64(value)) || math.IsInf(float64(value), 0) {
				t.Fatal("retained denoiser output is non-finite")
			}
			energy += math.Abs(float64(value))
		}
		if energy == 0 {
			t.Fatal("retained denoiser output is empty")
		}
	}
	if testcheck.MaxAbsDiff(outputs[0], outputs[1]) == 0 {
		t.Fatal("history-conditioned second chunk reproduced the first chunk")
	}
	retainedWall := time.Since(started)
	testcheck.NoError(t, session.Close())
	fresh := editDenoiser(t, checkpoint, geometry, 2, 1, 2, text)
	second := testcheck.Must(fresh.cold.PatchifyLatent(retainedDenoiserChunk(current, source, 1)))(t)
	coldSecond := testcheck.Must(fresh.RunChunk(t.Context(), second, blockE, headE, 0, true))(t)
	historyEffect := testcheck.MaxAbsDiff(outputs[1], coldSecond)
	if historyEffect == 0 {
		t.Fatal("retained self-attention history has no numerical effect")
	}
	t.Logf("LiveEdit retained denoiser: layers=%d tokens=%d context_projections=%d runs=%d wall=%.3fs weights=%.3fGiB peak=%.3fGiB graphs=%d launches=%d",
		stats.Layers, stats.HistoryTokens, stats.ContextProjections, stats.Runs, retainedWall.Seconds(),
		float64(stats.WeightBytes)/(1<<30), float64(memory.PeakBytes)/(1<<30), execution.GraphInstantiations, execution.GraphLaunches)
	t.Logf("LiveEdit retained history effect: max_abs=%.6g", historyEffect)
}

func TestLiveEditRetainedDenoiserReplaysExactly(t *testing.T) {
	checkpoint, _, text, _ := retainedEditFixture(t)
	geometry := LatentGeometry{
		Channels: checkpoint.Config.InDim, LatentFrames: 3, LatentHeight: 32, LatentWidth: 64,
		Grid: [3]int{3, 16, 32}, Seq: 3 * 16 * 32,
	}
	layers := 2
	session := editDenoiser(t, checkpoint, geometry, layers, 21, 21, text)
	combined := make([]float32, geometry.Channels*geometry.LatentFrames*geometry.LatentHeight*geometry.LatentWidth)
	for index := range combined {
		combined[index] = float32(index%257-128) / 257
	}
	patches := testcheck.Must(session.cold.PatchifyLatent(combined))(t)
	headE, blockE, err := CompileTimestepConditioning([]float64{900}, session.cold.timestepWeights)
	testcheck.NoError(t, err)
	run := func() ([]float32, [][2][sha256.Size]byte) {
		t.Helper()
		testcheck.NoError(t, session.ResetHistory())
		output := testcheck.Must(session.RunChunk(t.Context(), patches, blockE, headE, 0, true))(t)
		digests := make([][2][sha256.Size]byte, layers)
		for layer := range layers {
			for kind, buffer := range []*executor.DeviceBuffer{session.cacheKeys[layer], session.cacheValues[layer]} {
				value, err := buffer.Value(session.cold.currentSelfKeys[layer].Shape)
				if kind == 1 {
					value, err = buffer.Value(session.cold.currentSelfVals[layer].Shape)
				}
				testcheck.NoError(t, err)
				elements := testcheck.Must(value.Shape.Elements())(t)
				raw := make([]byte, int(elements)*4)
				testcheck.NoError(t, session.worker.Do(t.Context(), func(state *device.State) error {
					return state.Driver.MemcpyDtoH(raw, value.Pointer)
				}))
				digests[layer][kind] = sha256.Sum256(raw)
			}
		}
		return output, digests
	}
	first, firstDigests := run()
	second, secondDigests := run()
	for layer := range firstDigests {
		for kind, name := range []string{"key", "value"} {
			if firstDigests[layer][kind] != secondDigests[layer][kind] {
				t.Fatalf("retained replay layer=%d %s digest differs", layer, name)
			}
		}
	}
	if worst := testcheck.MaxAbsDiff(first, second); worst != 0 {
		t.Fatalf("retained replay head max_abs=%.6g", worst)
	}
}

func encodeRetainedDenoiserSource(t testing.TB, models string) []float32 {
	t.Helper()
	checkpoint := filepath.Join(models, "Wan2.1-T2V-1.3B", "Wan2.1_VAE.pth")
	catalog := testcheck.Must(pytorchzip.ReadCatalog(checkpoint))(t)
	graph := testcheck.Must(CompileVAEEncoderPlan(catalog.Tensors))(t)
	profile := SourceCodecProfile{InputChannels: graph.InputChannels, LatentChannels: graph.LatentChannels, Stride: graph.Stride, LatentStats: loadSourceCodecStats(t)}
	plan := testcheck.Must(CompileSourceCodecBoundary(profile, SourceVideoShape{Channels: 3, Frames: 5, Height: 32, Width: 32}))(t)
	input := loadRealSourceCrops(t, plan.Source)
	session := testcheck.Must(newVAEEncoderCUDASession(checkpoint, graph, 0))(t)
	defer session.Close()
	latent, _, err := session.Encode(t.Context(), plan, input)
	testcheck.NoError(t, err)
	return latent
}

func loadRetainedDenoiserCurrent(t testing.TB) []float32 {
	t.Helper()
	raw := testcheck.Must(os.ReadFile(testcheck.FixturePath(t, "fixtures/wan/g4_denoise.json")))(t)
	var manifest struct {
		Final struct {
			Values []float32 `json:"values"`
		} `json:"final_latent"`
	}
	testcheck.NoError(t, json.Unmarshal(raw, &manifest))
	if len(manifest.Final.Values) != 16*2*2*4 {
		t.Fatalf("Wan retained latent elements=%d", len(manifest.Final.Values))
	}
	return manifest.Final.Values
}

func retainedDenoiserChunk(current, source []float32, frame int) []float32 {
	const channels, frames, height, width = 16, 2, 2, 4
	const sourceHeight, sourceWidth = 4, 4
	spatial := height * width
	chunk := make([]float32, 2*channels*spatial)
	for channel := range channels {
		copy(chunk[channel*spatial:(channel+1)*spatial], current[(channel*frames+frame)*spatial:])
		for y := range height {
			src := ((channel*frames+frame)*sourceHeight + y) * sourceWidth
			dst := (channels+channel)*spatial + y*width
			copy(chunk[dst:dst+width], source[src:src+width])
		}
	}
	return chunk
}

func readRetainedDenoiserF32(t testing.TB, path string, elements int) []float32 {
	t.Helper()
	raw := testcheck.Must(os.ReadFile(path))(t)
	if len(raw) != elements*4 {
		t.Fatalf("retained context bytes=%d want=%d", len(raw), elements*4)
	}
	values := make([]float32, elements)
	for index := range values {
		values[index] = math.Float32frombits(binary.LittleEndian.Uint32(raw[4*index:]))
	}
	return values
}

// latentAgreement is how nearly got runs along want: their cosine, and the norm of their difference over want's.
func latentAgreement(got, want []float32) (cosine, normalizedRMS float64) {
	var dot, gotNorm, wantNorm, deltaNorm float64
	for index := range want {
		g, w := float64(got[index]), float64(want[index])
		dot += g * w
		gotNorm += g * g
		wantNorm += w * w
		delta := g - w
		deltaNorm += delta * delta
	}
	return dot / math.Sqrt(gotNorm*wantNorm), math.Sqrt(deltaNorm / wantNorm)
}

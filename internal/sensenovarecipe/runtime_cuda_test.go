//go:build modeltest

package sensenovarecipe

import (
	"bytes"
	"context"
	"testing"
	"time"

	"overgo/internal/jsonfile"
	"overgo/internal/latentimage"
	"overgo/internal/mediatest"
	"overgo/internal/recipe"
	"overgo/internal/routedlm"
	"overgo/internal/testcheck"
	"overgo/internal/workflowruntime"
)

// Run both fixed-output references under one exclusive measurement owner.
// The references cover the production device peripherals and the independent
// host-peripheral trajectory, including its native intermediate comparisons.
func TestSenseNovaOutputReferenceAcceptance(t *testing.T) {
	t.Run("production", TestSenseNovaProductionImageGeneration)
	t.Run("native", TestSenseNovaGenerationLeadership)
}

func TestSenseNovaProductionImageGeneration(t *testing.T) {
	var oracle generationLeadershipOracle
	testcheck.NoError(t, jsonfile.Decode(senseNovaGenerationGold, &oracle))
	request := GenerationRequest{
		Prompt: oracle.Request.Prompt, Width: oracle.Request.Width, Height: oracle.Request.Height,
		Steps: oracle.Request.Steps, Seed: oracle.Request.Seed, CFGScale: oracle.Request.CFGScale,
		TimestepShift: oracle.Request.TimestepShift,
	}
	result := runProductionImageGeneration(t, request)
	hash := senseNovaPicture(t, result.image.Data)
	if result.image.Width != request.Width || result.image.Height != request.Height || result.image.Channels != 3 {
		t.Fatalf("production image=%dx%dx%d; want %dx%dx3", result.image.Width, result.image.Height, result.image.Channels, request.Width, request.Height)
	}
	t.Logf("SenseNova production recipe: wall=%.3fs peak=%.3fGiB png=%s", result.wall.Seconds(), float64(result.peakBytes)/(1<<30), hash)
	// The recipe's run keeps its latent to itself: the request run again on the same generator decodes to the same
	// picture, and its latent is the one held to upstream's trajectory.
	plan := testcheck.Must(result.generator.prepare(t.Context(), request))(t)
	features := testcheck.Must(result.generator.integrate(t.Context(), plan))(t)
	if again := senseNovaPicture(t, testcheck.Must(result.generator.decode(t.Context(), features))(t).Data); again != hash {
		t.Fatalf("the request run again decodes to %s; the recipe's run to %s", again, hash)
	}
	holdProductionPicture(t, features.patches, hash)
}

// holdProductionPicture holds the production request's picture, whose pixels hash to hash, to its pin
// (senseNovaProductionPin), its latent to upstream's native trajectory (senseNovaGenerationGold) through
// holdNativePicture.
func holdProductionPicture(t testing.TB, latent []float32, hash string) {
	t.Helper()
	var oracle generationLeadershipOracle
	testcheck.NoError(t, jsonfile.Decode(senseNovaGenerationGold, &oracle))
	holdNativePicture(t, senseNovaProductionPin, "upstream SenseNova's native trajectory (fixtures/sensenova/generation_native_256.json), its last step's next latent",
		latent, oracle.Steps[len(oracle.Steps)-1].NextZ, hash)
}

// holdNativePicture holds the picture whose pixels hash to hash to its pin (name). Its parity is that of the latent it
// decodes (latent) against upstream's own trajectory for its request (reference): the last step's next latent at its
// probes (last), within the floor TestSenseNovaGenerationLeadership holds each step's next latent to
// (nativeNextLatentFloor).
func holdNativePicture(t testing.TB, name, reference string, latent []float32, last generationSample, hash string) {
	t.Helper()
	gap := checkGenerationSample(t, name+" next z native", latent, last, nativeNextLatentFloor)
	mediatest.HoldExactPin(t, "docs/verification/exact-pins/sensenovarecipe.json", name, hash, mediatest.NumericalInputs{}, func() mediatest.Parity {
		return mediatest.Parity{Reference: reference, Gap: "the latent the picture decodes, " + gap, Holds: !t.Failed()}
	})
}

type productionGenerationResult struct {
	image     latentimage.EncodedImage
	wall      time.Duration
	peakBytes uint64
	// admitted is the card memory the generator admits where it keeps both branches resident (holdBranches): their
	// weights and the headroom beside them; none where it keeps neither.
	admitted uint64
	// generator is the one the recipe ran on, open until the test ends.
	generator *Generator
}

func runProductionImageGeneration(t testing.TB, request GenerationRequest) productionGenerationResult {
	t.Helper()
	ctx := context.Background()
	started := time.Now()
	store, program, generator := newProductionGenerationFixture(t)
	definition := program.Definition()
	modelID := definition.Model
	runtime, err := workflowruntime.NewForProgram(store, program)
	testcheck.NoError(t, err)
	testcheck.NoError(t, RegisterRuntime(runtime, modelID, generator))
	input := definition.Inputs[0]
	operation, err := workflowruntime.ExecutionID(definition.ID, "sensenova/production")
	testcheck.NoError(t, err)
	result, err := runtime.ExecuteProgram(ctx, "sensenova/production", operation, nil, program, map[recipe.PortName]workflowruntime.Value{
		input.Name: {Kind: input.Data, Items: []workflowruntime.Datum{{Value: request}}},
	})
	if err != nil {
		stats := generator.Stats()
		t.Logf("SenseNova failed phases: steps=%d prepare=%.3fs vision=%.3fs condition=%.3fs body=%.3fs flow=%.3fs guidance=%.3fs decode=%.3fs",
			stats.Steps, stats.Prepare.Seconds(), stats.Vision.Seconds(), stats.Condition.Seconds(), stats.Body.Seconds(),
			stats.Flow.Seconds(), stats.Guidance.Seconds(), stats.Decode.Seconds())
		t.Fatal(err)
	}
	output := definition.Outputs[0]
	datum, one := result.Outputs[output.Name].Single()
	image, typed := datum.Value.(latentimage.EncodedImage)
	if !one || !typed || !result.Commit.Valid() {
		t.Fatalf("production output = (%T,%v,%v), commit=%s", datum.Value, one, typed, result.Commit)
	}
	if datum.Content == nil || datum.Content.Descriptor.MediaType != image.MediaType || !bytes.Equal(datum.Content.Data, image.Data) {
		t.Fatal("production artifact is not the encoded PNG")
	}
	memory, err := generator.worker.MemoryStats()
	testcheck.NoError(t, err)
	stats := generator.Stats()
	t.Logf("SenseNova production phases: steps=%d prepare=%.3fs vision=%.3fs condition=%.3fs body=%.3fs flow=%.3fs guidance=%.3fs decode=%.3fs",
		stats.Steps, stats.Prepare.Seconds(), stats.Vision.Seconds(), stats.Condition.Seconds(), stats.Body.Seconds(),
		stats.Flow.Seconds(), stats.Guidance.Seconds(), stats.Decode.Seconds())
	produced := productionGenerationResult{image: image, wall: time.Since(started), peakBytes: memory.PeakBytes, generator: generator}
	if generator.resident[0] != nil {
		produced.admitted = residentBranchHeadroomBytes
		for branch := range generator.resident {
			produced.admitted += testcheck.Must(routedlm.BranchWeightBytes(generator.source, generator.config, generator.binding, branch))(t)
		}
	}
	return produced
}

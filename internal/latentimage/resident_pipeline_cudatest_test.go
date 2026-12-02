//go:build cudatest

package latentimage

import (
	"math"
	"overgo/internal/media"
	"overgo/internal/tensor/dtype"
	"overgo/internal/tensor/reference"
	"overgo/internal/testcheck"
	"path/filepath"
	"testing"
)

func TestResidentImagePipelineRetainsTextAndLatentOnDevice(t *testing.T) {
	const (
		fixtureSeq   = 3
		fixtureGrid  = 1
		fixturePatch = 2
		fixtureSigma = 0.9
		fixtureDelta = -0.125
	)
	encoderSpec := syntheticEncoderSpec()
	transformerSpec := syntheticImageTransformerSpec(encoderSpec)
	encoderWeights := encoderStore(encoderSpec)
	transformerWeights := syntheticStore(transformerSpec)
	modelDir := t.TempDir()
	writePipelineWeights(t, filepath.Join(modelDir, "text_encoder"), encoderWeights, EncoderTensorShapes(encoderSpec))
	writePipelineWeights(t, filepath.Join(modelDir, "transformer"), transformerWeights, DenoiserTensorShapes(transformerSpec))

	encoder := testcheck.Must(CompileEncoderProgram(
		encoderSpec, float32(encoderSpec.RMSNormEps), fixtureSeq, dtype.F32,
	))(t)
	fusion := testcheck.Must(CompileFusionProgram(transformerSpec, 1e-5, attendedTextMask(fixtureSeq), dtype.F32))(t)
	denoiser := testcheck.Must(CompileDenoiserProgram(
		transformerSpec, 1e-5, attendedTextMask(fixtureSeq), nil, fixtureGrid, fixtureGrid, dtype.F32, false,
	))(t)
	vaeDecoder := syntheticVAEDecoder(t)
	vaeExtent := fixtureGrid * fixturePatch
	vae := testcheck.Must(CompileVAEProgram(vaeDecoder, vaeExtent, vaeExtent, dtype.F32))(t)
	ctx := t.Context()
	pipeline := testcheck.Must(NewResidentImagePipeline(ctx, encoder, fusion, denoiser, vae, fixtureTimestepProgram(transformerSpec), modelDir, 0))(t)
	defer closeReporting(t, ctx, pipeline)
	embed := f32slice(syntheticEncoderEmbed(fixtureSeq, encoderSpec.Hidden))
	conditioning := testcheck.Must(pipeline.Condition(ctx, "a fixture", embed))(t)
	defer conditioning.Release(ctx)
	initial := make([]float32, transformerSpec.InChannels)
	for index := range initial {
		initial[index] = float32(index+1) / float32(len(initial))
	}
	testcheck.NoError(t, pipeline.Begin(ctx, initial))
	testcheck.NoError(t, pipeline.Advance(ctx, fixtureSigma, fixtureDelta))
	got := testcheck.Must(pipeline.Latent(ctx))(t)

	hidden := testcheck.Must(encoder.RunHostFeed(
		reference.Execute, func(name string) ([]float32, error) { return encoderWeights[name], nil }, embed,
	))(t)
	host := testcheck.Must(NewDenoiser(transformerSpec, 1e-5, fixtureTimestepProgram(transformerSpec), transformerWeights))(t)
	velocity := testcheck.Must(denoiser.Forward(
		reference.Execute, host, f64of(initial), hidden.Data, fixtureSigma,
	))(t)
	const deviceTolerance = 5e-3
	for index, value := range got {
		want := initial[index] + fixtureDelta*velocity.Velocity[index]
		if delta := math.Abs(float64(value - want)); !(delta <= deviceTolerance) {
			t.Fatalf("latent[%d] = %g, want %g (delta %g)", index, value, want, delta)
		}
	}
	pixels, height, width, err := pipeline.DecodeHWC(ctx)
	testcheck.NoError(t, err)
	unpacked := testcheck.Must(media.UnpackPlanar(got, vaeDecoder.ZDim, fixtureGrid, fixtureGrid, fixturePatch, media.PatchChannelsFirst))(t)
	wantPixels, wantHeight, wantWidth, err := vaeDecoder.DecodeImage(unpacked, vaeExtent, vaeExtent)
	testcheck.NoError(t, err)
	if height != wantHeight || width != wantWidth {
		t.Fatalf("decoded geometry = %dx%d, want %dx%d", width, height, wantWidth, wantHeight)
	}
	const vaeTolerance = 5e-3
	plane := height * width
	for position := range plane {
		for channel := range vaeDecoder.OutChannels {
			gotIndex, wantIndex := position*vaeDecoder.OutChannels+channel, channel*plane+position
			if delta := math.Abs(float64(pixels[gotIndex] - wantPixels[wantIndex])); !(delta <= vaeTolerance) {
				t.Fatalf("pixel[%d,%d] = %g, want %g (delta %g)", position, channel, pixels[gotIndex], wantPixels[wantIndex], delta)
			}
		}
	}
}

package latentvideo

import (
	"math"
	"path/filepath"
	"slices"
	"testing"

	"overgo/internal/checked"
	"overgo/internal/media"
	"overgo/internal/safetensors"
	"overgo/internal/testcheck"
)

// smallEncoder writes the least checkpoint a causal encoder compiles from (three input channels, two features) and
// compiles it as a served one is: from the file's own catalog.
func smallEncoder(t *testing.T) (checkpoint string, graph vaeEncoderPlan, tensors int) {
	const in, feature, kernel = 3, 2, 3
	const qkv, moment = 3 * feature, 2 * feature
	shapes := map[string][]int{
		"encoder.conv1.weight": {feature, in, kernel, kernel, kernel}, "encoder.conv1.bias": {feature},
		"encoder.downsamples.0.residual.0.gamma":  {feature},
		"encoder.downsamples.0.residual.2.weight": {feature, feature, kernel, kernel, kernel}, "encoder.downsamples.0.residual.2.bias": {feature},
		"encoder.downsamples.0.residual.3.gamma":  {feature},
		"encoder.downsamples.0.residual.6.weight": {feature, feature, kernel, kernel, kernel}, "encoder.downsamples.0.residual.6.bias": {feature},
		"encoder.middle.0.norm.gamma":    {feature},
		"encoder.middle.0.to_qkv.weight": {qkv, feature, 1, 1}, "encoder.middle.0.to_qkv.bias": {qkv},
		"encoder.middle.0.proj.weight": {feature, feature, 1, 1}, "encoder.middle.0.proj.bias": {feature},
		"encoder.head.0.gamma":  {feature},
		"encoder.head.2.weight": {moment, feature, kernel, kernel, kernel}, "encoder.head.2.bias": {moment},
		"conv1.weight": {moment, moment, 1, 1, 1}, "conv1.bias": {moment},
	}
	values := map[string][]float32{}
	for name, shape := range shapes {
		elements, _ := checked.ProductInt(shape...)
		tensor := make([]float32, elements)
		for index := range tensor {
			tensor[index] = float32(0.4 * math.Sin(float64(len(name)*31+index*7+len(tensor))))
		}
		values[name] = tensor
	}
	checkpoint = filepath.Join(t.TempDir(), "encoder.safetensors")
	testcheck.NoError(t, safetensors.Save(checkpoint, values, shapes, nil))
	return checkpoint, testcheck.Must(CompileVAEEncoderPlan(testcheck.Must(readWanCatalog(checkpoint))(t)))(t), len(shapes)
}

func TestVAEEncoderPlanCompilesInventory(t *testing.T) {
	_, plan, tensors := smallEncoder(t)
	wantPrefixes := []string{"encoder.conv1", "encoder.downsamples.0", "encoder.middle.0", "encoder.head", "conv1"}
	if plan.InputChannels != 3 || plan.LatentChannels != 2 || plan.MomentChannels != 4 ||
		plan.UsedTensorCount != tensors || plan.UsedWeightBytes <= 0 ||
		!slices.Equal(codecOperationNames(plan.Operations), wantPrefixes) {
		t.Fatalf("encoder plan = %+v prefixes=%v", plan, codecOperationNames(plan.Operations))
	}
}

// A clip's latent is the encoder's mean taken through the profile's statistics once. Statistics of mean zero and
// deviation one leave a mean as it is, so they read the encoder's own mean through the same call.
func TestAClipLatentIsNormalisedOnce(t *testing.T) {
	checkpoint, graph, _ := smallEncoder(t)
	planWith := func(stats VAELatentStats) sourceCodecPlan {
		return testcheck.Must(CompileSourceCodecBoundary(SourceCodecProfile{
			InputChannels: graph.InputChannels, LatentChannels: graph.LatentChannels, Stride: graph.Stride, LatentStats: stats,
		}, SourceVideoShape{Channels: graph.InputChannels, Frames: 5, Height: 8, Width: 8}))(t)
	}
	plain := planWith(VAELatentStats{Mean: []float32{0, 0}, Std: []float32{1, 1}})
	scaled := planWith(VAELatentStats{Mean: []float32{0.75, -1.25}, Std: []float32{2.5, 0.5}})
	source := make([]float32, graph.InputChannels*5*8*8)
	for index := range source {
		source[index] = float32(math.Cos(float64(index) * 0.37))
	}
	mean := testcheck.Must(EncodeClipLatent(t.Context(), checkpoint, graph, plain, source))(t)
	got := testcheck.Must(EncodeClipLatent(t.Context(), checkpoint, graph, scaled, source))(t)
	want := make([]float32, len(mean))
	testcheck.NoError(t, normalizeSourceLatent(want, mean, scaled))
	if slices.Max(mean) == slices.Min(mean) || !slices.Equal(got, want) {
		t.Fatalf("a clip latent of %d values is not its encoder's mean normalised once: first %v, want %v", len(want), got[:4], want[:4])
	}
}

func codecOperationNames[Bindings any](ops []media.CodecOperation[Bindings]) []string {
	names := make([]string, len(ops))
	for index, op := range ops {
		names[index] = op.Name
	}
	return names
}

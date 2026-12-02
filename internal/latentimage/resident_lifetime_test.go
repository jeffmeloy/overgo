//go:build cudatest

package latentimage

import (
	"context"
	"testing"

	"overgo/internal/graphruntime"
	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
	"overgo/internal/tensor/reference"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

func TestResidentFixtureCleanupUsesLiveContext(t *testing.T) {
	builder := tensor.NewBuilder()
	input := builder.Input("cleanup", dtype.F32, tensor.MustShape(1))
	fixture := newResidentFixture(t, t.Context(), "cleanup fixture", t.TempDir(), nil, builder.Scale(input, 2))
	testcheck.NoError(t, fixture.runtime.BindF32(t.Context(), fixture.graph, "cleanup fixture", input, []float32{1}))
	// testing cancels t.Context before invoking the helper's cleanup callback.
	// The bound weight requires worker submission even after that cancellation.
}

func TestResidentDecodeCancellationReusesStorage(t *testing.T) {
	for _, name := range []string{"first-session", "second-session"} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			checkDecodeLifetimeFixture(t)
		})
	}
}

func checkDecodeLifetimeFixture(t *testing.T) {
	t.Helper()
	runtime := testcheck.Must(graphruntime.NewResidentSession(0))(t)
	pipeline := &ResidentImagePipeline{runtime: runtime}
	t.Cleanup(testutil.Closer(t, context.WithoutCancel(t.Context()), pipeline))
	builder := tensor.NewBuilder()
	shape := tensor.MustShape(4)
	input := builder.Input("input", dtype.F32, shape)
	upload := builder.Scale(input, 1)
	bridge := builder.Scale(input, 1)
	decoded := builder.Scale(input, 2)
	compile := func(dynamic []*tensor.Tensor, output *tensor.Tensor) *graphruntime.ResidentProgram {
		t.Helper()
		program := testcheck.Must(runtime.Compile(t.Context(), "lifetime fixture", dynamic, output))(t)
		return program
	}
	uploader := compile(nil, upload)
	pipeline.vaeBridge, pipeline.vae = compile([]*tensor.Tensor{input}, bridge), compile([]*tensor.Tensor{input}, decoded)
	pipeline.vaeOutput = bridge
	pipeline.VAE = &VAEProgram{Output: decoded, OutH: 1, OutW: 4}
	initial := testcheck.Must(runtime.Retain(t.Context(), uploader, map[*tensor.Tensor]reference.Value{
		input: {Shape: shape, Data: []float32{1, -2, 0, 0.125}},
	}, nil))(t)
	value, ok := initial.Value(upload)
	if !ok {
		t.Fatal("fixture upload is unavailable")
	}
	pipeline.latent = &residentLatent{outputs: initial, node: upload, value: value}
	assertCanceledDecodeStorage(t, pipeline)
}

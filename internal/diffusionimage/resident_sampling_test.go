package diffusionimage

import (
	"context"
	"errors"
	"math/rand"
	"slices"
	"sync/atomic"
	"testing"

	"overgo/internal/capabilityruntime"
	"overgo/internal/graphruntime"
	"overgo/internal/sampling"
	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
	"overgo/internal/tensor/reference"
	"overgo/internal/testcheck"
)

// samplingCancellation stops at a check count learned from a completed
// single-step control. Host and device sampling use the same test mechanism.
type samplingCancellation struct {
	context.Context
	checks atomic.Int64
	limit  int64
	cancel context.CancelCauseFunc
}

func (ctx *samplingCancellation) Err() error {
	if count := ctx.checks.Add(1); ctx.limit > 0 && count >= ctx.limit {
		ctx.cancel(context.Canceled)
	}
	return ctx.Context.Err()
}

func TestHostSamplingCancellationRecovery(t *testing.T) {
	fixture := loadGolden[uditTinyFixture](t, "fixtures/simplediffusion/udit_tiny.json")
	model := compileTiny(t, fixture)
	// Two iterations provide a boundary after one completed forward pass.
	const steps, seed = 2, int64(7)
	want := testcheck.Must(model.Sample(t.Context(), fixture.B, fixture.H, fixture.W, steps, seed))(t)
	probe := &samplingCancellation{Context: t.Context()}
	if _, err := model.Sample(probe, fixture.B, fixture.H, fixture.W, 1, seed); err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithCancelCause(t.Context())
	defer cancel(nil)
	boundary := &samplingCancellation{Context: ctx, limit: probe.checks.Load() + 1, cancel: cancel}
	if _, err := model.Sample(boundary, fixture.B, fixture.H, fixture.W, steps, seed); !errors.Is(err, context.Canceled) {
		t.Fatal("host sampler ignored work-boundary cancellation", err)
	}
	got, err := model.Sample(t.Context(), fixture.B, fixture.H, fixture.W, steps, seed)
	if err != nil || !slices.Equal(got, want) {
		t.Fatal("cancellation changed subsequent host sample", err)
	}
}

func TestResidentGeneratorCancellationBeforeLoad(t *testing.T) {
	ctx, cancel := context.WithCancelCause(t.Context())
	cancel(context.Canceled)
	request := Request{Height: 1, Width: 1, Steps: 1}
	if _, err := LoadResidentGenerator(ctx, t.TempDir(), request); !errors.Is(err, context.Canceled) {
		t.Fatal("canceled request reached artifact loading", err)
	}
	var generator *ResidentGenerator
	if err := generator.Reset(ctx, request); !errors.Is(err, context.Canceled) {
		t.Fatal("reset discarded request cancellation", err)
	}
}

func TestResidentSamplingContractAcceptance(t *testing.T) {
	// The scalar is broadcast without changing the reference's two rounded
	// operations. An explicit F32 conversion prevents a host fused multiply-add.
	builder := tensor.NewBuilder()
	shape := tensor.MustShape(3, 2)
	input := builder.Input("input", dtype.F32, shape)
	velocity := builder.Input("velocity", dtype.F32, shape)
	delta, next := samplingUpdate(builder, input, velocity)
	testcheck.NoError(t, builder.Err())
	x := []float32{1, -2, 0, 7, -8, 0.125}
	v := []float32{-3, 2, 9, -0.125, 4, 11}
	for _, steps := range []int{1, 3, 8} {
		dt := float32(1) / float32(steps)
		result := testcheck.Must(reference.Execute([]*tensor.Tensor{next}, map[*tensor.Tensor]reference.Value{
			input: {Shape: shape, Data: x}, velocity: {Shape: shape, Data: v},
			delta: {Shape: delta.Shape, Data: []float32{dt}},
		}))(t)
		for index, value := range result[next].Data {
			if want := x[index] + float32(v[index]*dt); value != want {
				t.Fatalf("steps=%d element=%d got=%g want=%g", steps, index, value, want)
			}
		}
	}
	var unavailable *ResidentForward
	if _, err := unavailable.Sample(t.Context(), 1, 0); err == nil {
		t.Fatal("unavailable sampler accepted")
	}
	testcheck.NoError(t, unavailable.Close(t.Context()))
}

func (forward *ResidentForward) Execute(ctx context.Context, input []float32) ([]float32, error) {
	if forward == nil || forward.session == nil || len(input) != forward.batch*forward.image.channels*forward.image.height*forward.image.width {
		return nil, errors.New("diffusionimage: resident forward input mismatch")
	}
	graphInput := forward.layout(input, nchwToGraphImage)
	value, err := reference.NewValue(forward.input.Shape, graphInput)
	if err != nil {
		return nil, err
	}
	result, err := forward.session.Execute(ctx, forward.program, map[*tensor.Tensor]reference.Value{forward.input: value})
	if err != nil {
		return nil, err
	}
	return forward.layout(result[forward.output].Data, graphImageToNCHW), nil
}

func (forward *ResidentForward) Stats(ctx context.Context) (graphruntime.ResidentStats, error) {
	if forward == nil || forward.session == nil {
		return graphruntime.ResidentStats{}, errors.New("diffusionimage: resident forward is unavailable")
	}
	return forward.session.Stats(ctx)
}

func (m *Model) Sample(ctx context.Context, b, imgH, imgW, steps int, seed int64) ([]float32, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	sampler, err := autonomousFlow(steps)
	if err != nil {
		return nil, err
	}
	rng := rand.New(rand.NewSource(seed))
	x := make([]float32, b*m.Cfg.InChannels*imgH*imgW)
	for i := range x {
		x[i] = float32(rng.NormFloat64())
	}
	return sampling.Walk(ctx, sampler, x, func(_ int, x []float32) ([]float32, error) {
		return m.Forward(x, b, imgH, imgW)
	})
}

func (m *Model) integrate(ctx context.Context, plan samplePlan) (sampleFeatures, error) {
	request := plan.request
	pixels, err := m.Sample(ctx, request.batch(), request.Height, request.Width, request.Steps, request.Seed)
	return sampleFeatures{pixels: pixels, height: request.Height, width: request.Width, steps: request.Steps, batch: request.batch(),
		sheet: request.Sheet}, err
}

// TestAResidentGeneratorRefusesAnotherGeometry holds a resident generator's reset to the one refusal its director
// retires a session for (director-retire): a request of another size or batch than the session was compiled for is
// refused by capabilityruntime.ErrResidentRefuses, so a session is loaded for it, and one of its own is taken.
func TestAResidentGeneratorRefusesAnotherGeometry(t *testing.T) {
	t.Parallel()
	generator := &ResidentGenerator{forward: &ResidentForward{}, height: 2, width: 2, batch: 1}
	if err := generator.Reset(t.Context(), Request{Height: 1, Width: 1, Steps: 1}); !errors.Is(err, capabilityruntime.ErrResidentRefuses) {
		t.Errorf("a 1x1 request to a 2x2 session reset with %v; want it refused for a session loaded for it", err)
	}
	if err := generator.Reset(t.Context(), Request{Height: 2, Width: 2, Steps: 1}); err != nil {
		t.Errorf("a 2x2 request to a 2x2 session reset with %v; want it taken", err)
	}
}

package main

import (
	"math"
	"testing"

	"overgo/internal/routedlm"
	"overgo/internal/tensor/dtype"
	"overgo/internal/testcheck"
)

// boundsTestValues are n deterministic BF16 values in [-scale, scale).
func boundsTestValues(n, stride int, scale float32) []float32 {
	values := make([]float32, n)
	for i := range values {
		values[i] = dtype.RoundBF16(scale * (float32((i*stride)%101)/50.5 - 1))
	}
	return values
}

func boundsTestMatrix(in, out, stride int) routedlm.BF16Matrix {
	data := make([]uint16, in*out)
	for i, v := range boundsTestValues(in*out, stride, 1/float32(math.Sqrt(float64(in)))) {
		data[i] = dtype.Float32ToBF16(v)
	}
	return routedlm.BF16Matrix{Data: data, In: in, Out: out}
}

func boundsTestMLP(in, mid, out, stride int) routedlm.FlowMLPWeights {
	return routedlm.FlowMLPWeights{
		W0: boundsTestMatrix(in, mid, stride), B0: boundsTestValues(mid, stride+2, 1),
		W2: boundsTestMatrix(mid, out, stride+4), B2: boundsTestValues(out, stride+6, 1),
	}
}

// nextBF16 is the BF16 value one step above v: the smallest drift a BF16-storing device can show.
func nextBF16(v float32) float32 {
	bits := dtype.Float32ToBF16(v)
	switch {
	case v == 0:
		bits = 1
	case v > 0:
		bits++
	default:
		bits--
	}
	return dtype.BF16ToFloat32(bits)
}

// requireDriftRejected checks a native-BF16 verdict at its edge: a device at every span's upper end passes, and one
// BF16 step above it on any element fails. It returns the smallest old relative measure of such a step,
// worst|d|/max|host|, which the retired fixed tolerances compared.
func requireDriftRejected(t *testing.T, name string, host []float32, spans []span) float64 {
	t.Helper()
	if _, _, err := nativeBF16Verdict(host, host, spans); err != nil {
		t.Fatalf("%s: the host itself is rejected: %v", name, err)
	}
	edge := make([]float32, len(spans))
	for i, s := range spans {
		edge[i] = float32(s.hi)
	}
	if _, _, err := nativeBF16Verdict(edge, host, spans); err != nil {
		t.Fatalf("%s: a device at the derived edge is rejected: %v", name, err)
	}
	oldMeasure := math.Inf(1)
	for i := range spans {
		drifted := append([]float32(nil), edge...)
		drifted[i] = nextBF16(edge[i])
		worst, _, err := nativeBF16Verdict(drifted, host, spans)
		if err == nil {
			t.Fatalf("%s: a device one BF16 step past element %d's derived span is accepted", name, i)
		}
		oldMeasure = min(oldMeasure, worst/maxAbs(host))
	}
	return oldMeasure
}

func TestNativeAndEulerParityRejectUnboundDrift(t *testing.T) {
	t.Parallel()
	const hidden, frequencies, flow, rows = 24, 16, 8, 3
	plan := routedlm.FlowPlan{Hidden: hidden, FrequencyDim: frequencies, FlowDim: flow, SinusoidalPeriod: 10000, TEps: 0.05}
	weights := routedlm.FlowTerminalWeights{
		Timestep:   boundsTestMLP(frequencies, hidden, hidden, 37),
		NoiseScale: boundsTestMLP(frequencies, hidden, hidden, 41),
		Head:       boundsTestMLP(hidden, hidden, flow, 43),
	}

	const normalizedNoise = 0.125
	condition := testcheck.Must(routedlm.FlowConditionRow(weights, plan, 0, normalizedNoise))(t)
	timestepRow, noiseRow, err := conditionFrequencies(plan, 0, normalizedNoise)
	testcheck.NoError(t, err)
	conditionMeasure := requireDriftRejected(t, "flow condition", condition, flowConditionSpans(weights, timestepRow, noiseRow))

	states := boundsTestValues(rows*hidden, 53, 2)
	z := make([]float32, rows*flow)
	velocity := testcheck.Must(routedlm.FlowHeadVelocity(weights.Head, plan, states, z, 0))(t)
	denominator := float32(max(1-0, plan.TEps))
	headMeasure := requireDriftRejected(t, "flow head", velocity, flowHeadSpans(weights.Head, states, z, rows, denominator))

	// The fixture's step is bf16(z + bf16(dt*v)); the device graph's is F32 z + float32(dt)*v.
	const dt = 0.75
	zs, vs := boundsTestValues(64, 59, 3), boundsTestValues(64, 61, 2)
	oracle, device := make([]float32, len(zs)), make([]float32, len(zs))
	for i := range zs {
		oracle[i] = dtype.RoundBF16(zs[i] + dtype.RoundBF16(float32(dt)*vs[i]))
		device[i] = zs[i] + float32(dt)*vs[i]
	}
	if _, _, err := eulerVerdict(dt, zs, vs, device, oracle); err != nil {
		t.Fatalf("the device's own step against the fixture's arithmetic is rejected: %v", err)
	}
	eulerMeasure := math.Inf(1)
	for i := range device {
		drifted := append([]float32(nil), device...)
		drifted[i] = nextBF16(oracle[i])
		if drifted[i] == device[i] {
			continue
		}
		worst, _, err := eulerVerdict(dt, zs, vs, drifted, oracle)
		if err == nil {
			t.Fatalf("a device one BF16 step from the oracle at element %d is accepted", i)
		}
		eulerMeasure = min(eulerMeasure, worst/maxAbs(oracle))
	}
	// A reference that rounds the step once (routedlm.FlowEulerStep's storage) is not the fixture's arithmetic.
	single := append([]float32(nil), zs...)
	testcheck.NoError(t, routedlm.FlowEulerStep(single, vs, float32(dt)))
	differs := false
	for i := range single {
		differs = differs || single[i] != oracle[i]
	}
	if !differs {
		t.Fatal("the test's steps never tell single from double BF16 rounding")
	}
	if _, _, err := eulerVerdict(dt, zs, vs, device, single); err == nil {
		t.Fatal("an oracle rounded once is accepted as the fixture's double-rounded step")
	}
	t.Logf("smallest rejected drift as the old worst|d|/max|ref|: condition %.3e, head %.3e, euler %.3e",
		conditionMeasure, headMeasure, eulerMeasure)
}

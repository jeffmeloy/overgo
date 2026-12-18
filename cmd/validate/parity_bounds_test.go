package main

import (
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"math"
	"os"
	"slices"
	"testing"

	"overgo/internal/routedlm"
	"overgo/internal/tensor/dtype"
	"overgo/internal/testcheck"
)

// TestWorstAbsoluteDifferenceRejectsMissingOrNonfinitePairs checks the
// comparison and the two encodings accepted by the trajectory reader.
func TestWorstAbsoluteDifferenceRejectsMissingOrNonfinitePairs(t *testing.T) {
	t.Parallel()
	a := []float32{1, 2}
	if diff := worstAbs(a, []float32{-1, 2}); diff != 2 {
		t.Fatalf("finite difference %g", diff)
	}
	if !math.IsInf(worstAbs(nil, nil), 1) {
		t.Fatal("empty comparison produced a finite error")
	}
	for _, b := range [][]float32{nil, {1}, {1, 2, 3}, {1, float32(math.NaN())}, {1, float32(math.Inf(1))}} {
		if !math.IsInf(worstAbs(a, b), 1) || !math.IsInf(worstAbs(b, a), 1) {
			t.Errorf("invalid pair %v and %v produced a finite error", a, b)
		}
	}
	if _, _, err := nativeBF16Verdict(nil, nil, nil); err == nil {
		t.Error("empty BF16 comparison passed")
	}
	encode := base64.StdEncoding.EncodeToString
	bad := encode(binary.LittleEndian.AppendUint32(nil, math.Float32bits(float32(math.NaN()))))
	for _, v := range []sampledTensor{
		{},
		{Indices: []int64{1}, Values: []float64{0}},
		{Indices: []int64{0}, Values: []float64{0}, NonFinite: 1},
		{Indices: []int64{0}, Values: []float64{math.NaN()}, NonFinite: 1},
		{Indices: []int64{0}, Values: []float64{math.MaxFloat64}},
		{IndicesLEI64Base64: encode(make([]byte, 8)), ValuesLEF32Base64: bad},
	} {
		v.Elements, v.Shape = 1, []int{1}
		if _, _, err := v.samples(); err == nil {
			t.Errorf("accepted unreadable samples %+v", v)
		}
	}
	var edit editOracle
	raw := testcheck.Must(os.ReadFile(testcheck.FixturePath(t, "fixtures/sensenova/edit_oracle_v3_256.json")))(t)
	testcheck.NoError(t, json.Unmarshal(raw, &edit))
	for _, v := range []sampledTensor{edit.SourceContract.Pixels, edit.SourceContract.Embedding, edit.PrefixKV["0"].Conditional.Keys, edit.PrefixLayers["0"].Conditional} {
		if got := testcheck.Must(v.sampleCount())(t); got != 64 {
			t.Fatalf("edit oracle returned %d of 64 probes", got)
		}
	}
}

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
	// The former host rule rounded only the sum. It must still be rejected.
	single := slices.Clone(device)
	dtype.RoundBF16Slice(single)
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

// TestEulerMatchesGenerationAndEdit checks all aligned probes, including the edit oracle's binary samples.
func TestEulerMatchesGenerationAndEdit(t *testing.T) {
	t.Parallel()
	for _, fixture := range []struct {
		name          string
		steps, probes int
	}{{"fixtures/sensenova/generation_oracle_256.json", 2, 16}, {"fixtures/sensenova/edit_oracle_v3_256.json", 1, 64}} {
		var oracle genOracle
		raw := testcheck.Must(os.ReadFile(testcheck.FixturePath(t, fixture.name)))(t)
		testcheck.NoError(t, json.Unmarshal(raw, &oracle))
		if len(oracle.Steps) != fixture.steps {
			t.Fatalf("%s: got %d steps, want %d", fixture.name, len(oracle.Steps), fixture.steps)
		}
		for i, step := range oracle.Steps {
			zi, z, err := step.Z.samples()
			testcheck.NoError(t, err)
			vi, v, err := step.GuidedVelocity.samples()
			testcheck.NoError(t, err)
			ni, next, err := step.NextZ.samples()
			testcheck.NoError(t, err)
			if len(zi) != fixture.probes || !slices.Equal(zi, vi) || !slices.Equal(zi, ni) {
				t.Fatalf("%s step %d: want %d aligned probes", fixture.name, i, fixture.probes)
			}
			testcheck.NoError(t, routedlm.FlowEulerStep(z, v, float32(step.NextTimestep-step.Timestep)))
			for j, want := range next {
				if math.Float32bits(z[j]) != math.Float32bits(want) {
					t.Errorf("%s step %d probe %d: got %g, want %g", fixture.name, i, zi[j], z[j], want)
				}
			}
		}
	}
}

package main

// Bounds for the SenseNova device verdicts, derived per element from the operation, its operands and the dtypes it
// rounds through, never from the result being judged. Each bound is a span: an interval that holds the value every
// implementation the verdict compares can produce for that element (the device kernels' and the host's, or the
// fixture's recorded arithmetic). Both sides round to BF16 at the same points with the same round-to-nearest-even, so
// a span stays a point wherever the F32-level differences cannot reach a BF16 rounding boundary: the device must then
// match the host exactly, and it may differ by a BF16 step only where the arithmetic allows one.
//
// The device's F32 kernels run with -use_fast_math (ex2.approx, div.approx, ftz in ops_f32.ptx); their errors are the
// CUDA C++ Programming Guide's intrinsic maxima (__expf: 2 + floor(|1.173x|) ulp; __fdividef: 2 ulp for divisors in
// [2^-126, 2^126]) and the CUDA Math API's erff (2 ulp) with its inner ex2.approx (2 ulp). cuBLAS accumulates BF16
// products in F32 in any order and, on tensor cores, may truncate: each addition errs by at most one F32 ulp.

import (
	"fmt"
	"math"

	"overgo/internal/routedlm"
	"overgo/internal/tensor/dtype"
)

const (
	// f32Ulp is one F32 unit in the last place at one (F32 keeps 23 fraction bits): no faithfully rounded F32 operation
	// errs by more than f32Ulp times its result, and a round-to-nearest one by half of it.
	f32Ulp = 0x1p-23
	// f64Ulp is one F64 unit in the last place at one (F64 keeps 52 fraction bits).
	f64Ulp = 0x1p-52
	// f32MinNormal is the smallest normal F32, 2^-126: what a flush-to-zero kernel loses on a subnormal operand or result.
	f32MinNormal = math.SmallestNonzeroFloat32 / f32Ulp
)

// span holds every value one element can take under each implementation a verdict compares.
type span struct{ lo, hi float64 }

func (s span) magnitude() float64 { return max(math.Abs(s.lo), math.Abs(s.hi)) }

func (s span) widened(radius float64) span { return span{s.lo - radius, s.hi + radius} }

func (s span) holds(value float32) bool {
	v := float64(value)
	return v >= s.lo && v <= s.hi
}

// f32Rounded widens a span by one round-to-nearest F32 operation on either side, flushes included.
func (s span) f32Rounded() span { return s.widened(f32Ulp/2*s.magnitude() + f32MinNormal) }

// bf16Rounded is the span after both sides round to BF16: rounding is monotone, so every rounded value lies between
// the rounded ends. Every value a span holds is an F32, so converting an end to F32 first keeps it on its side.
func (s span) bf16Rounded() span {
	return span{float64(dtype.RoundBF16(float32(s.lo))), float64(dtype.RoundBF16(float32(s.hi)))}
}

// hull is the smallest span holding both.
func (s span) hull(other span) span { return span{min(s.lo, other.lo), max(s.hi, other.hi)} }

// gamma is the classic bound on n rounded operations of the given unit: n*unit/(1-n*unit).
func gamma(n int, unit float64) float64 {
	nu := float64(n) * unit
	if nu >= 1 {
		return math.Inf(1)
	}
	return nu / (1 - nu)
}

func pointSpans(values []float32) []span {
	out := make([]span, len(values))
	for i, v := range values {
		out[i] = span{float64(v), float64(v)}
	}
	return out
}

func bf16Spans(spans []span) []span {
	out := make([]span, len(spans))
	for i, s := range spans {
		out[i] = s.bf16Rounded()
	}
	return out
}

// linearSpans is bf16(x*W^T + bias) over rows: the device rounds its F32 activation to BF16 and accumulates the exact
// BF16 products in F32; the host accumulates them in F64 and casts to F32; each adds the F32 bias in F32.
func linearSpans(w routedlm.BF16Matrix, x []span, bias []float32, rows int) []span {
	inputs := make([]span, len(x))
	for i, s := range x {
		inputs[i] = s.hull(s.bf16Rounded())
	}
	weights := make([]float64, len(w.Data))
	for i, bits := range w.Data {
		weights[i] = float64(dtype.BF16ToFloat32(bits))
	}
	// The device's F32 accumulation, the host's F64 one and this bound's own F64 sums.
	accumulation := gamma(w.In, f32Ulp) + 2*gamma(w.In+1, f64Ulp)
	out := make([]span, rows*w.Out)
	for r := range rows {
		row := inputs[r*w.In : (r+1)*w.In]
		for o := range w.Out {
			var lower, upper, scale float64
			for i, weight := range weights[o*w.In : (o+1)*w.In] {
				a, b := weight*row[i].lo, weight*row[i].hi
				lower += min(a, b)
				upper += max(a, b)
				scale += math.Abs(weight) * row[i].magnitude()
			}
			product := span{lower, upper}.widened(accumulation * scale).f32Rounded()
			out[r*w.Out+o] = span{product.lo + float64(bias[o]), product.hi + float64(bias[o])}.f32Rounded()
		}
	}
	return bf16Spans(out)
}

// gatedActivation is f(x) = x*gate(x) for a gate in (0,1) whose derivative never exceeds slope, so |f'| <= 1 +
// |x|*slope; host evaluates it in F64 and casts to F32, device is the fast-math kernel's absolute error at |x| and
// |f(x)| (both errors grow with either).
type gatedActivation struct {
	host   func(x float64) float64
	slope  float64
	device func(x, f float64) float64
}

// siluActivation is x*sigmoid(x) (silu_f32: x / (1 + ex2.approx(-x*log2(e))) through div.approx).
var siluActivation = gatedActivation{
	host:  func(x float64) float64 { return x / (1 + math.Exp(-x)) },
	slope: 1.0 / 4,
	device: func(x, f float64) float64 {
		// __expf's ulps and the F32 add, relative. Past a divisor of 2^126 __fdividef returns zero, losing
		// |f| < |x|*2^-126; a |x| so large the denominator is not positive inverts the span, which then holds nothing.
		denominator := 1 - (2+math.Floor(1.173*x))*f32Ulp - f32Ulp/2
		return f*((1+2*f32Ulp)/denominator-1) + (1+x)*f32MinNormal
	},
}

// geluErfActivation is x*Phi(x) (gelu_erf_f32: 0.5*x*(1 + erff(x*float32(1/sqrt2)))).
var geluErfActivation = gatedActivation{
	host:  func(x float64) float64 { return 0.5 * x * (1 + math.Erf(x/math.Sqrt2)) },
	slope: 1 / math.Sqrt(2*math.Pi),
	device: func(x, f float64) float64 {
		root := float64(float32(1 / math.Sqrt2))
		argument := x * (math.Abs(root-1/math.Sqrt2) + root*f32Ulp/2)
		// erff's 2 ulp and its inner ex2.approx's 2 ulp, of a value below one.
		erf := 2/math.Sqrt(math.Pi)*argument + 4*f32Ulp/2
		// 1 + erf adds once (|1 + erf| <= 2), the final product rounds once.
		return 0.5*x*(erf+f32Ulp)*(1+f32Ulp/2) + f32Ulp/2*f + 2*f32MinNormal
	},
}

// activationSpans maps spans through f: the image of [lo, hi] lies within f(mid) +- L*halfWidth, and each side's
// evaluation error at the span's largest |x| and |f| widens it.
func activationSpans(x []span, f gatedActivation) []span {
	out := make([]span, len(x))
	for i, s := range x {
		mid, half := (s.lo+s.hi)/2, (s.hi-s.lo)/2
		lipschitz := 1 + s.magnitude()*f.slope
		center := f.host(mid)
		// Either form takes at most six F64 operations, each erring by at most f64Ulp of its operands.
		image := span{center, center}.widened(lipschitz*half + gamma(6, f64Ulp)*(math.Abs(mid)+math.Abs(center)))
		host := gamma(6, f64Ulp)*(s.magnitude()+image.magnitude()) + f32Ulp/2*image.magnitude()
		out[i] = image.widened(max(host, f.device(s.magnitude(), image.magnitude())))
	}
	return out
}

// sumSpans is bf16(a + b) with the sum taken in F32 on both sides.
func sumSpans(a, b []span) []span {
	out := make([]span, len(a))
	for i := range a {
		out[i] = span{a[i].lo + b[i].lo, a[i].hi + b[i].hi}.f32Rounded()
	}
	return bf16Spans(out)
}

// flowMLPSpans is one two-linear flow MLP: linear0 -> bf16(activation) -> linear2, each linear BF16-rounded.
func flowMLPSpans(w routedlm.FlowMLPWeights, x []span, rows int, f gatedActivation) []span {
	mid := linearSpans(w.W0, x, w.B0, rows)
	mid = bf16Spans(activationSpans(mid, f))
	return linearSpans(w.W2, mid, w.B2, rows)
}

// flowConditionSpans bounds routedlm.FlowConditionRow against its device graph: two SiLU embedders over the
// BF16-rounded frequency rows, summed and BF16-rounded.
func flowConditionSpans(w routedlm.FlowTerminalWeights, timestepFrequencies, noiseFrequencies []float32) []span {
	timestep := flowMLPSpans(w.Timestep, pointSpans(timestepFrequencies), 1, siluActivation)
	noise := flowMLPSpans(w.NoiseScale, pointSpans(noiseFrequencies), 1, siluActivation)
	return sumSpans(timestep, noise)
}

// flowHeadSpans bounds routedlm.FlowHeadVelocity against its device graph: the exact-erf GELU head, then
// v = bf16((x - z) / denominator), which the host divides in F32 and the device multiplies by the F32 reciprocal.
func flowHeadSpans(w routedlm.FlowMLPWeights, hidden, z []float32, rows int, denominator float32) []span {
	out := flowMLPSpans(w, pointSpans(hidden), rows, geluErfActivation)
	velocity := make([]span, len(out))
	for i, s := range out {
		d := float64(denominator)
		exact := span{(s.lo - float64(z[i])) / d, (s.hi - float64(z[i])) / d}
		velocity[i] = exact.widened(gamma(3, f32Ulp/2)*exact.magnitude() + 3*f32MinNormal)
	}
	return bf16Spans(velocity)
}

// eulerSpans bounds one FlowMatchEuler step next = z + dt*v from the fixture's own z and v, so no step's error
// reaches the next: device is the device graph's F32 z + float32(dt)*v (fused or not); oracle is the fixture's
// recorded arithmetic bf16(z + bf16(dt*v)), with the product taken in F32 or exactly and dt in F32 or F64.
func eulerSpans(dt float64, z, v []float32) (device, oracle []span) {
	step := float64(float32(dt))
	device, oracle = make([]span, len(z)), make([]span, len(z))
	for i := range z {
		product := step * float64(v[i])
		device[i] = span{float64(z[i]) + product, float64(z[i]) + product}.
			widened(f32Ulp/2*math.Abs(product) + f32MinNormal).f32Rounded()
		reference := span{dt * float64(v[i]), dt * float64(v[i])}.
			widened(math.Abs(step-dt) * math.Abs(float64(v[i]))).f32Rounded().bf16Rounded()
		oracle[i] = span{float64(z[i]) + reference.lo, float64(z[i]) + reference.hi}.f32Rounded().bf16Rounded()
	}
	return device, oracle
}

// spanCheck fails when a value leaves its span, naming the first such element and the arithmetic it broke.
func spanCheck(role string, values []float32, spans []span) error {
	if len(values) != len(spans) {
		return fmt.Errorf("%s: %d values for %d derived spans", role, len(values), len(spans))
	}
	for i, v := range values {
		if !spans[i].holds(v) {
			return fmt.Errorf("%s[%d]=%.9g outside its derived span [%.9g, %.9g]", role, i, v, spans[i].lo, spans[i].hi)
		}
	}
	return nil
}

// widestSpan is the largest width of any span: the most two implementations may differ on one element.
func widestSpan(spans []span) float64 {
	widest := 0.0
	for _, s := range spans {
		widest = max(widest, s.hi-s.lo)
	}
	return widest
}

// nativeBF16Verdict judges a native-BF16 device result against the F64-accumulating host: the host must lie in the
// derived spans (else the derivation no longer describes the host's arithmetic) and so must the device. It returns
// the worst device-host difference and the widest span.
func nativeBF16Verdict(device, host []float32, spans []span) (worst, bound float64, err error) {
	worst, bound = worstAbs(device, host), widestSpan(spans)
	if err = spanCheck("host", host, spans); err != nil {
		return worst, bound, fmt.Errorf("derived bound does not hold the host: %w", err)
	}
	return worst, bound, spanCheck("device", device, spans)
}

// eulerVerdict judges a device FlowMatchEuler step against the fixture's next_z: the oracle must follow its recorded
// BF16 arithmetic and the device its F32 one, from the same z, v and dt. It returns the worst device-oracle difference
// and the widest span either may take.
func eulerVerdict(dt float64, z, v, device, oracle []float32) (worst, bound float64, err error) {
	deviceSpans, oracleSpans := eulerSpans(dt, z, v)
	worst = worstAbs(device, oracle)
	for i, device := range deviceSpans {
		either := device.hull(oracleSpans[i])
		bound = max(bound, either.hi-either.lo)
	}
	if err = spanCheck("oracle next_z", oracle, oracleSpans); err != nil {
		return worst, bound, err
	}
	return worst, bound, spanCheck("device next_z", device, deviceSpans)
}

// conditionFrequencies are the timestep and noise-scale sinusoidal rows, BF16-rounded as the device GEMM converts its
// F32 input and as routedlm.ScalarConditionRow rounds them.
func conditionFrequencies(plan routedlm.FlowPlan, timestep, normalizedNoise float64) (timestepRow, noiseRow []float32, err error) {
	if timestepRow, err = routedlm.SinusoidalEmbedding([]float64{timestep}, plan.FrequencyDim, plan.SinusoidalPeriod, 1); err != nil {
		return nil, nil, err
	}
	if noiseRow, err = routedlm.SinusoidalEmbedding([]float64{normalizedNoise}, plan.FrequencyDim, plan.SinusoidalPeriod, 1); err != nil {
		return nil, nil, err
	}
	dtype.RoundBF16Slice(timestepRow)
	dtype.RoundBF16Slice(noiseRow)
	return timestepRow, noiseRow, nil
}

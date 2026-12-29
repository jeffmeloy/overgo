package reference

import (
	"math"
	"reflect"
	"slices"
	"testing"

	"overgo/internal/hostmath"
	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
	"overgo/internal/testcheck"
)

func TestRoPEMultiNativePairing(t *testing.T) {
	// llama.cpp 42fc243060709331ff9b158a9ed2cbe37219ae83, CPU
	// ggml_rope_multi(IMROPE): axis interleaving retains NeoX channel pairs.
	want := []float32{-1.6955925, -1.1213882, 2.5030532, 3.9759822, -4.8088427, 6.224346, 7.1926856, 8.011964}
	data := []float32{1, 2, 3, 4, 5, 6, 7, 8}
	for _, tail := range [][]float32{nil, {101, 102}} {
		inputData := append(slices.Clone(data), tail...)
		expected := append(slices.Clone(want), tail...)
		builder := tensor.NewBuilder()
		input := builder.Input("native-rope-input", dtype.F32, tensor.MustShape(uint64(len(inputData)), 1, 1))
		positions := [4][]uint32{{3}, {5}, {7}, {0}}
		output := builder.RoPEWithOptions(input, tensor.RoPEOptions{
			Layout: tensor.RoPELayoutNeoX, MultiPositions: &positions,
			Sections: [4]int32{2, 1, 1, 0}, InterleavedSections: true,
			RotaryDimensions: uint32(len(data)), FrequencyBase: 10000, FrequencyScale: 1,
		})
		testcheck.NoError(t, builder.Err())
		value := testcheck.Must(NewValue(input.Shape, inputData))(t)
		results := testcheck.Must(Execute([]*tensor.Tensor{output}, map[*tensor.Tensor]Value{input: value}))(t)
		// Two float32 rotations of one pair: here the angle is float64 and its cosine and sine are stored (one
		// rounding each), then two products and a sum (three); ggml builds the angle by one float32 product per pair
		// (pairs of them) after its powf, takes cosf/sinf (two roundings: within an ulp) and rotates (three), and
		// prints the result (one). An angle's relative error moves the output by up to angle times the pair's
		// magnitude, the largest position and the largest NeoX pair (4, 8) bounding both.
		const pairs, position, pairMagnitude = 4, 7, 4 + 8
		testcheck.RequireRounded(t, "native rotary", results[output].Data, expected, 1+3+pairs+2+2+3+1, 0, position*pairMagnitude)
	}
}

// TestExecuteOperationRefusesInvalidAttributes holds the one-node bridge to the attribute contract a compiled graph holds.
//   - another operation's attributes and a pointer to the operation's own are refused before any arithmetic reads them
func TestExecuteOperationRefusesInvalidAttributes(t *testing.T) {
	t.Parallel()
	const fixtureWidth = 4
	shape := tensor.MustShape(fixtureWidth)
	input := Value{Shape: shape, Data: make([]float32, fixtureWidth)}
	for _, attributes := range []tensor.Attributes{tensor.ClampAttributes{}, &tensor.ScaleAttributes{}} {
		node := &tensor.Tensor{Type: dtype.F32, Shape: shape, Op: tensor.OpScale, Attrs: attributes}
		if _, err := ExecuteOperation(node, []Value{input}); err == nil {
			t.Errorf("scale with attributes %T executed, want a refusal", attributes)
		}
	}
}

func TestBorrowedValueValidatesShapeWithoutCopy(t *testing.T) {
	shape := tensor.MustShape(2)
	data := []float32{1, 2}
	value := testcheck.Must(BorrowedValue(shape, data))(t)
	data[0] = 3
	if value.Data[0] != 3 {
		t.Fatal("borrowed value did not retain caller storage")
	}
	if _, err := BorrowedValue(shape, data[:1]); err == nil {
		t.Fatal("borrowed value accepted mismatched storage")
	}
}

func TestExecuteElementwiseNormSoftmax(t *testing.T) {
	builder := tensor.NewBuilder()
	shape := tensor.MustShape(4, 2)
	left := builder.Input("left", dtype.F32, shape)
	right := builder.Input("right", dtype.F32, shape)
	output := builder.Softmax(builder.RMSNorm(builder.Add(left, right), 1e-5))
	testcheck.NoError(t, builder.Err())
	leftValue, _ := NewValue(shape, []float32{1, 2, 3, 4, -1, -2, -3, -4})
	rightValue, _ := NewValue(shape, []float32{1, 1, 1, 1, 1, 1, 1, 1})
	program := testcheck.Must(Compile(output))(t)
	inputs := program.NewInputs()
	testcheck.NoError(t, inputs.Set(left, leftValue))
	testcheck.NoError(t, inputs.Set(right, rightValue))
	results := testcheck.Must(program.Execute(inputs, program.NewWorkspace()))(t)
	got := results[output]
	for row := range 2 {
		var sum float32
		for _, value := range got.Data[row*4 : row*4+4] {
			sum += value
		}
		// Each probability: its float64 exponential stored, the float64 sum stored, one division (three float32
		// roundings); the test's float32 sum of four adds three more. The probabilities sum to one.
		testcheck.RequireRounded(t, "softmax row sum", []float32{sum}, []float64{1}, 3+3, 4+1, 1)
	}
}

func TestExecuteReLUSquared(t *testing.T) {
	builder := tensor.NewBuilder()
	input := builder.Input("input", dtype.F32, tensor.MustShape(5))
	output := builder.ReLUSquared(input)
	value, _ := NewValue(input.Shape, []float32{-2, -0.5, 0, 1.5, 3})
	results := testcheck.Must(Execute(
		[]*tensor.Tensor{output},
		map[*tensor.Tensor]Value{input: value},
	))(t)
	want := []float32{0, 0, 0, 2.25, 9}
	for index := range want {
		if results[output].Data[index] != want[index] {
			t.Fatalf(
				"ReLU squared[%d] = %v, want %v",
				index,
				results[output].Data[index],
				want[index],
			)
		}
	}
}

func TestExecuteGELUErf(t *testing.T) {
	builder := tensor.NewBuilder()
	input := builder.Input("input", dtype.F32, tensor.MustShape(5))
	output := builder.GELUErf(input)
	values := []float32{-2, -0.5, 0, 1.5, 3}
	value, _ := NewValue(input.Shape, values)
	results := testcheck.Must(Execute([]*tensor.Tensor{output}, map[*tensor.Tensor]Value{input: value}))(t)
	for index, item := range results[output].Data {
		// The executor's float64 expression, in its order, stored once: bit for bit.
		want := float32(0.5 * float64(values[index]) * (1 + math.Erf(float64(values[index])/math.Sqrt2)))
		if math.Float32bits(item) != math.Float32bits(want) {
			t.Fatalf("GELU erf[%d] = %v, want %v", index, item, want)
		}
	}
}

func TestExecuteClamp(t *testing.T) {
	builder := tensor.NewBuilder()
	input := builder.Input("input", dtype.F32, tensor.MustShape(5))
	output := builder.Clamp(input, -1, 2)
	value, _ := NewValue(input.Shape, []float32{-3, -1, 0.5, 2, 4})
	results := testcheck.Must(Execute([]*tensor.Tensor{output}, map[*tensor.Tensor]Value{input: value}))(t)
	want := []float32{-1, -1, 0.5, 2, 2}
	for index, item := range results[output].Data {
		if item != want[index] {
			t.Fatalf("clamp[%d] = %v, want %v", index, item, want[index])
		}
	}
}

func TestCacheStoreRoundsAndWidensHalfRows(t *testing.T) {
	t.Parallel()
	b := tensor.NewBuilder()
	x := b.Input("x", dtype.F32, tensor.MustShape(2, 2))
	y := b.GroupSlice(b.StoreCache(x, dtype.F16), 0, 2, 1, 2)
	testcheck.NoError(t, b.Err())
	// Half-way between representable values, including the subnormal range.
	v := testcheck.Must(NewValue(x.Shape, []float32{1 + 0x1p-11, 1 + 3*0x1p-11, -1 - 3*0x1p-11, 0x1p-25}))(t)
	got := testcheck.Must(Execute([]*tensor.Tensor{y}, map[*tensor.Tensor]Value{x: v}))(t)
	if y.Type != dtype.F32 || !slices.Equal(got[y].Data, []float32{1, 1 + 0x1p-9, -1 - 0x1p-9, 0}) {
		t.Fatalf("widened half rows = %v", got[y])
	}
}

func TestExecuteBF16Round(t *testing.T) {
	builder := tensor.NewBuilder()
	input := builder.Input("input", dtype.F32, tensor.MustShape(6))
	output := builder.BF16Round(input)
	values := []float32{1, 1.00390625, 1.01171875, -1.01171875, float32(math.Inf(1)), float32(math.NaN())}
	value, _ := NewValue(input.Shape, values)
	results := testcheck.Must(Execute([]*tensor.Tensor{output}, map[*tensor.Tensor]Value{input: value}))(t)
	want := []float32{1, 1, 1.015625, -1.015625, float32(math.Inf(1)), values[5]}
	for index, item := range results[output].Data {
		if math.Float32bits(item) != math.Float32bits(want[index]) {
			t.Fatalf("BF16 round[%d] = %08x, want %08x", index, math.Float32bits(item), math.Float32bits(want[index]))
		}
	}
}

func TestExecuteXIELU(t *testing.T) {
	builder := tensor.NewBuilder()
	input := builder.Input("input", dtype.F32, tensor.MustShape(5))
	output := builder.XIELU(input, 0.8, 0.2, 0.5, -0.1)
	value, _ := NewValue(input.Shape, []float32{-2, -0.5, 0, 1.5, 3})
	results := testcheck.Must(Execute([]*tensor.Tensor{output}, map[*tensor.Tensor]Value{input: value}))(t)
	want := []float32{
		(float32(math.Expm1(-2))+2)*0.8 - 1,
		(float32(math.Expm1(-0.5))+0.5)*0.8 - 0.25,
		float32(math.Expm1(-0.1)) * 0.8,
		0.2*1.5*1.5 + 0.5*1.5,
		0.2*3*3 + 0.5*3,
	}
	// The executor: the stored coefficients (one rounding each) and epsilon (one), expm1 stored (one), and a float32
	// product, product, and sum (three); the test's float32 chain makes as many. The largest terms: 0.2*3*3 + 0.5*3.
	testcheck.RequireRounded(t, "xIELU", results[output].Data, want, 2*(2+1+1+3), 0, 0.2*3*3+0.5*3)
}

func TestExecuteAffineLayerNorm(t *testing.T) {
	builder := tensor.NewBuilder()
	input := builder.Input("input", dtype.F32, tensor.MustShape(4, 2))
	weight := builder.Input("weight", dtype.F32, tensor.MustShape(4))
	bias := builder.Input("bias", dtype.F32, tensor.MustShape(4))
	output := builder.AffineLayerNorm(input, weight, bias, 1e-5)
	inputValue, _ := NewValue(input.Shape, []float32{
		1, 2, 3, 4,
		-4, -2, 0, 2,
	})
	weightValue, _ := NewValue(weight.Shape, []float32{1, 2, 3, 4})
	biasValue, _ := NewValue(bias.Shape, []float32{0.5, -0.5, 1, -1})
	results := testcheck.Must(Execute([]*tensor.Tensor{output}, map[*tensor.Tensor]Value{
		input:  inputValue,
		weight: weightValue,
		bias:   biasValue,
	}))(t)
	for row := range 2 {
		values := results[output].Data[row*4 : row*4+4]
		for column, value := range values {
			normalized := (value - biasValue.Data[column]) / weightValue.Data[column]
			if math.IsNaN(float64(normalized)) || math.IsInf(float64(normalized), 0) {
				t.Fatalf("LayerNorm row %d contains invalid value %v", row, value)
			}
		}
	}
	want := make([]float64, len(inputValue.Data))
	for row := range 2 {
		values := inputValue.Data[row*4 : row*4+4]
		var mean, variance float64
		for _, value := range values {
			mean += float64(value) / 4
		}
		for _, value := range values {
			variance += (float64(value) - mean) * (float64(value) - mean) / 4
		}
		for column, value := range values {
			want[row*4+column] = (float64(value)-mean)/math.Sqrt(variance+float64(float32(1e-5)))*float64(weightValue.Data[column]) + float64(biasValue.Data[column])
		}
	}
	// The executor: mean and inverse stored, the float32 difference and product (four float32 roundings), then the
	// weight's product and the bias's sum (two); float64 sums of four and the root and division on both sides. The
	// largest terms: |x - mean| * inverse * weight + |bias| for the row whose deviation is 3 (row 1, weight 4).
	testcheck.RequireRounded(t, "affine LayerNorm", results[output].Data, want, 4+2, 2*(4+4+3), 3/math.Sqrt(5)*4+1)
}

func TestExecuteSigmoidSoftplusAndL2Norm(t *testing.T) {
	builder := tensor.NewBuilder()
	input := builder.Input("input", dtype.F32, tensor.MustShape(3, 2))
	sigmoid := builder.Sigmoid(input)
	softplus := builder.Softplus(input)
	normalized := builder.L2Norm(builder.Add(sigmoid, softplus), 1e-6)
	testcheck.NoError(t, builder.Err())
	value, _ := NewValue(input.Shape, []float32{-100, 0, 100, -2, 1, 3})
	results := testcheck.Must(Execute(
		[]*tensor.Tensor{sigmoid, softplus, normalized},
		map[*tensor.Tensor]Value{input: value},
	))(t)
	if results[sigmoid].Data[0] != 0 || results[sigmoid].Data[1] != 0.5 ||
		results[softplus].Data[2] != 100 {
		t.Fatalf("unexpected sigmoid/softplus values: %v %v", results[sigmoid].Data, results[softplus].Data)
	}
	for row := range 2 {
		var sumSquares float64
		for _, item := range results[normalized].Data[row*3 : row*3+3] {
			sumSquares += float64(item) * float64(item)
		}
		// Each element: its float32 sigmoid and softplus and their sum (three roundings, each stored from float64),
		// the stored inverse and its product (two); squared, each relative error doubles. The test's float64 squares
		// and sum of three.
		testcheck.RequireRounded(t, "L2Norm squared norm", []float64{sumSquares}, []float64{1}, 2*(3+2), 3+3+3, 1)
	}
}

func TestExecuteAtan(t *testing.T) {
	builder := tensor.NewBuilder()
	input := builder.Input("input", dtype.F32, tensor.MustShape(3))
	output := builder.Atan(input)
	testcheck.NoError(t, builder.Err())
	values := testcheck.Must(Execute([]*tensor.Tensor{output}, map[*tensor.Tensor]Value{
		input: {Shape: input.Shape, Data: []float32{-1, 0, 1}},
	}))(t)
	want := []float32{-math.Pi / 4, 0, math.Pi / 4}
	// math.Atan (within an ulp: two float64 roundings) stored once; the constant stored once.
	testcheck.RequireRounded(t, "atan", values[output].Data, want, 1+1, 2, math.Pi/4)
}

func TestExecuteRoPENormalWithFrequencyFactors(t *testing.T) {
	builder := tensor.NewBuilder()
	input := builder.Input("input", dtype.F32, tensor.MustShape(4, 1, 1))
	factors := builder.Input("factors", dtype.F32, tensor.MustShape(2))
	output := builder.RoPEWithOptions(input, tensor.RoPEOptions{Layout: tensor.RoPELayoutNormal, Positions: []uint32{2}, FrequencyFactors: factors, RotaryDimensions: 4, FrequencyBase: 1, FrequencyScale: 1})
	testcheck.NoError(t, builder.Err())
	inputValue, _ := NewValue(input.Shape, []float32{1, 0, 1, 0})
	factorValue, _ := NewValue(factors.Shape, []float32{1, 2})
	results := testcheck.Must(Execute([]*tensor.Tensor{output}, map[*tensor.Tensor]Value{
		input:   inputValue,
		factors: factorValue,
	}))(t)
	want := []float32{
		float32(math.Cos(2)),
		float32(math.Sin(2)),
		float32(math.Cos(1)),
		float32(math.Sin(1)),
	}
	// Base one makes every angle the position over its factor, exactly; rotating (1, 0) multiplies by one and adds
	// zero, so each output is its float64 cosine or sine stored once, as the want is: bit for bit.
	if !slices.Equal(results[output].Data, want) {
		t.Fatalf("RoPE output = %v, want %v", results[output].Data, want)
	}
}

func TestExecuteSSMConv(t *testing.T) {
	builder := tensor.NewBuilder()
	input := builder.Input("input", dtype.F32, tensor.MustShape(5, 2, 1))
	weights := builder.Input("weights", dtype.F32, tensor.MustShape(3, 2))
	output := builder.SSMConv(input, weights)
	testcheck.NoError(t, builder.Err())
	inputValue, _ := NewValue(input.Shape, []float32{
		1, 2, 3, 4, 5,
		10, 20, 30, 40, 50,
	})
	weightValue, _ := NewValue(weights.Shape, []float32{
		1, 0, -1,
		0.1, 0.2, 0.3,
	})
	results := testcheck.Must(Execute([]*tensor.Tensor{output}, map[*tensor.Tensor]Value{
		input:   inputValue,
		weights: weightValue,
	}))(t)
	want := []float32{-2, 14, -2, 20, -2, 26}
	// A float32 dot of three taps (three roundings) on weights stored from tenths (one); the largest terms are the
	// last window's 30*0.1 + 40*0.2 + 50*0.3.
	testcheck.RequireRounded(t, "SSMConv", results[output].Data, want, 3+1, 0, 30*0.1+40*0.2+50*0.3)
}

func TestExecuteSSMScan(t *testing.T) {
	builder := tensor.NewBuilder()
	state := builder.Input("state", dtype.F32, tensor.MustShape(2, 1, 1, 1))
	x := builder.Input("x", dtype.F32, tensor.MustShape(1, 1, 2, 1))
	dt := builder.Input("dt", dtype.F32, tensor.MustShape(1, 2, 1))
	a := builder.Input("a", dtype.F32, tensor.MustShape(1, 1))
	beta := builder.Input("beta", dtype.F32, tensor.MustShape(2, 1, 2, 1))
	c := builder.Input("c", dtype.F32, tensor.MustShape(2, 1, 2, 1))
	output := builder.SSMScan(state, x, dt, a, beta, c)
	testcheck.NoError(t, builder.Err())
	feeds := map[*tensor.Tensor]Value{}
	feeds[state], _ = NewValue(state.Shape, []float32{1, 2})
	feeds[x], _ = NewValue(x.Shape, []float32{2, 3})
	feeds[dt], _ = NewValue(dt.Shape, []float32{0, 0})
	feeds[a], _ = NewValue(a.Shape, []float32{0})
	feeds[beta], _ = NewValue(beta.Shape, []float32{1, 0, 0, 1})
	feeds[c], _ = NewValue(c.Shape, []float32{1, 1, 2, -1})
	results := testcheck.Must(Execute([]*tensor.Tensor{output}, feeds))(t)
	logTwo := float32(math.Log(2))
	want := []float32{3 + 2*logTwo, logTwo, 1 + 2*logTwo, 2 + 3*logTwo}
	// Softplus(0) = log 2 stored (one rounding), x*delta (one), the state's factor product and update (three), the
	// output's float32 sum of two (two); the test stores log 2 and makes a product and a sum (three). The largest
	// terms: state 2 plus 3*log 2 from the second token.
	testcheck.RequireRounded(t, "SSMScan", results[output].Data, want, 1+1+3+2+3, 2, 2+3*math.Ln2)
}

func TestRecurrentStateEditMatchesItsFormula(t *testing.T) {
	t.Parallel()
	// Different extents make a key/value transpose or head permutation visible.
	const keys, values, heads = 3, 5, 2
	const epsilon, factor = float32(1e-12), float32(0.07)
	b := tensor.NewBuilder()
	shape := tensor.MustShape(keys, values, heads, 1)
	x := b.Input("state", dtype.F32, shape)
	bias := b.Input("B", dtype.F32, shape)
	gain := b.Input("G", dtype.F32, tensor.MustShape(keys, 1, heads, 1))
	state := Value{Shape: shape, Data: make([]float32, keys*values*heads)}
	offset := Value{Shape: shape, Data: make([]float32, len(state.Data))}
	slope := Value{Shape: gain.Shape, Data: make([]float32, keys*heads)}
	for i := range state.Data {
		if i%keys != 0 {
			state.Data[i] = float32(i-13) / 8
		}
		offset.Data[i] = float32(i+1) / 16
	}
	for i := range slope.Data {
		slope.Data[i] = float32(i-2) / 4
	}
	if b.RecurrentStateEdit(x, nil, nil, 0, epsilon) != x {
		t.Fatal("zero strength added graph work")
	}
	y := b.RecurrentStateEdit(x, bias, gain, factor, epsilon)
	testcheck.NoError(t, b.Err())
	got := testcheck.Must(Execute([]*tensor.Tensor{y}, map[*tensor.Tensor]Value{x: state, bias: offset, gain: slope}))(t)[y]
	want := make([]float64, len(state.Data))
	var magnitude float64
	for h := range heads {
		for k := range keys {
			var squares float64
			for v := range values {
				a := float64(state.Data[(h*values+v)*keys+k])
				squares += a * a
			}
			rms := math.Sqrt(squares/values + float64(epsilon))
			for v := range values {
				i := (h*values+v)*keys + k
				a := float64(state.Data[i])
				g := float64(slope.Data[h*keys+k]) * a / rms
				want[i] = a + float64(factor)*(float64(offset.Data[i])+g)
				magnitude = max(magnitude, math.Abs(a)+float64(factor)*(math.Abs(float64(offset.Data[i]))+math.Abs(g)))
			}
		}
	}
	// The reference rounds the inverse, normalized value, gain product,
	// bias sum, scale and residual. Both RMS reductions accumulate in F64.
	testcheck.RequireRounded(t, "edited state", got.Data, want, 6, 2*(2*values+8), magnitude)
	b.RecurrentStateEdit(x, bias, bias, factor, epsilon)
	if b.Err() == nil {
		t.Fatal("accepted a gain per value")
	}
}

func TestExecuteGatedDeltaNet(t *testing.T) {
	builder := tensor.NewBuilder()
	q := builder.Input("q", dtype.F32, tensor.MustShape(2, 1, 2, 1))
	k := builder.Input("k", dtype.F32, tensor.MustShape(2, 1, 2, 1))
	v := builder.Input("v", dtype.F32, tensor.MustShape(2, 1, 2, 1))
	gate := builder.Input("gate", dtype.F32, tensor.MustShape(1, 1, 2, 1))
	beta := builder.Input("beta", dtype.F32, tensor.MustShape(1, 1, 2, 1))
	state := builder.Input("state", dtype.F32, tensor.MustShape(2, 2, 1, 1))
	output := builder.GatedDeltaNet(q, k, v, gate, beta, state)
	testcheck.NoError(t, builder.Err())
	qValue, _ := NewValue(q.Shape, []float32{1, 1, 1, -1})
	kValue, _ := NewValue(k.Shape, []float32{1, 0, 0, 1})
	vValue, _ := NewValue(v.Shape, []float32{2, 3, 4, 5})
	gateValue, _ := NewValue(gate.Shape, []float32{0, 0})
	betaValue, _ := NewValue(beta.Shape, []float32{1, 1})
	stateValue, _ := NewValue(state.Shape, []float32{0, 0, 0, 0})
	results := testcheck.Must(Execute([]*tensor.Tensor{output}, map[*tensor.Tensor]Value{
		q: qValue, k: kValue, v: vValue, gate: gateValue,
		beta: betaValue, state: stateValue,
	}))(t)
	rootTwo := float32(math.Sqrt(2))
	want := []float32{
		rootTwo, 3 / rootTwo,
		-rootTwo, -rootTwo,
		2, 4, 3, 5,
	}
	// The executor's float32 state update and read-out on whole numbers are exact but for the stored scale
	// 1/sqrt(2) and its product (two roundings); the test stores sqrt(2) and divides (two). The largest terms are
	// the state's |2| + |3| and |4| + |5| read by a query of ones, over sqrt(2).
	testcheck.RequireRounded(t, "GatedDeltaNet", results[output].Data, want, 2+2, 2, (4+5)/math.Sqrt2)
}

func TestExecuteGatedLinearAttention(t *testing.T) {
	builder := tensor.NewBuilder()
	shape := tensor.MustShape(2, 1, 2, 1)
	key := builder.Input("key", dtype.F32, shape)
	value := builder.Input("value", dtype.F32, shape)
	receptance := builder.Input("receptance", dtype.F32, shape)
	decay := builder.Input("decay", dtype.F32, shape)
	state := builder.Input("state", dtype.F32, tensor.MustShape(2, 2, 1, 1))
	output := builder.GatedLinearAttention(key, value, receptance, decay, state, 1)
	feeds := map[*tensor.Tensor]Value{
		key:        {Shape: shape, Data: []float32{1, 2, 2, 1}},
		value:      {Shape: shape, Data: []float32{3, 4, 1, 2}},
		receptance: {Shape: shape, Data: []float32{5, 6, 1, 1}},
		decay:      {Shape: shape, Data: []float32{0.5, 0.25, 0.5, 0.5}},
		state:      {Shape: state.Shape, Data: make([]float32, 4)},
	}
	results := testcheck.Must(Execute([]*tensor.Tensor{output}, feeds))(t)
	want := []float32{34.5, 46, 4.5, 7, 1.75, 2.75, 3, 4}
	// Small whole numbers, halves and quarters: every product and sum the float32 recurrence makes is exact.
	if !slices.Equal(results[output].Data, want) {
		t.Fatalf("GatedLinearAttention output = %v, want %v", results[output].Data, want)
	}
}

func TestExecuteRWKV6(t *testing.T) {
	builder := tensor.NewBuilder()
	shape := tensor.MustShape(2, 1, 2, 1)
	key := builder.Input("key", dtype.F32, shape)
	value := builder.Input("value", dtype.F32, shape)
	receptance := builder.Input("receptance", dtype.F32, shape)
	first := builder.Input("first", dtype.F32, tensor.MustShape(2, 1))
	decay := builder.Input("decay", dtype.F32, shape)
	state := builder.Input("state", dtype.F32, tensor.MustShape(2, 2, 1, 1))
	output := builder.WKV6(key, value, receptance, first, decay, state)
	feeds := map[*tensor.Tensor]Value{
		key:        {Shape: shape, Data: []float32{1, 2, 2, 1}},
		value:      {Shape: shape, Data: []float32{3, 4, 1, 2}},
		receptance: {Shape: shape, Data: []float32{5, 6, 1, 1}},
		first:      {Shape: first.Shape, Data: []float32{0.5, 0.25}},
		decay:      {Shape: shape, Data: []float32{0.5, 0.25, 0.5, 0.5}},
		state:      {Shape: state.Shape, Data: make([]float32, 4)},
	}
	results := testcheck.Must(Execute([]*tensor.Tensor{output}, feeds))(t)
	want := []float32{16.5, 22, 10.25, 14.5, 3.5, 6, 4, 6}
	// Small whole numbers, halves and quarters: every product and sum the float32 recurrence makes is exact.
	if !slices.Equal(results[output].Data, want) {
		t.Fatalf("WKV6 output = %v, want %v", results[output].Data, want)
	}
}

func TestExecuteSumRowsAndRWKV7(t *testing.T) {
	builder := tensor.NewBuilder()
	rows := builder.Input("rows", dtype.F32, tensor.MustShape(3, 2))
	reduced := builder.SumRows(rows)
	shape := tensor.MustShape(2, 1, 1, 1)
	receptance := builder.Input("receptance", dtype.F32, shape)
	decay := builder.Input("decay", dtype.F32, shape)
	key := builder.Input("key", dtype.F32, shape)
	value := builder.Input("value", dtype.F32, shape)
	a := builder.Input("a", dtype.F32, shape)
	bVector := builder.Input("b", dtype.F32, shape)
	state := builder.Input("state", dtype.F32, tensor.MustShape(2, 2, 1, 1))
	packed := builder.WKV7(receptance, decay, key, value, a, bVector, state)
	results := testcheck.Must(Execute([]*tensor.Tensor{reduced, packed}, map[*tensor.Tensor]Value{
		rows:       {Shape: rows.Shape, Data: []float32{1, 2, 3, 4, 5, 6}},
		receptance: {Shape: shape, Data: []float32{5, 6}},
		decay:      {Shape: shape, Data: []float32{0.5, 0.25}},
		key:        {Shape: shape, Data: []float32{1, 2}},
		value:      {Shape: shape, Data: []float32{3, 4}},
		a:          {Shape: shape, Data: []float32{0.1, 0.2}},
		bVector:    {Shape: shape, Data: []float32{0.3, 0.4}},
		state:      {Shape: state.Shape, Data: []float32{1, 2, 3, 4}},
	}))(t)
	for index, want := range []float32{6, 15} {
		if results[reduced].Data[index] != want {
			t.Fatalf("SumRows output[%d] = %v, want %v", index, results[reduced].Data[index], want)
		}
	}
	// The float32 recurrence on tenths stored (one rounding each): state*a sum of two (three roundings), the next
	// state's three products and two sums (four on its longest path), the read-out's sum of two (three); the want's
	// decimal stored once. The largest terms: receptance 6 times a next state of at most 4*0.25 + 4*2 + 11*0.4.
	wantPacked := []float32{58.45, 85.79, 3.65, 6.7, 5.83, 9.44}
	testcheck.RequireRounded(t, "WKV7", results[packed].Data, wantPacked, 1+3+4+3+1, 0, 5*(2*0.5+3*1+1.1*0.3)+6*(4*0.25+4*2+1.1*0.4)+5*(1*0.5+3*1+1.1*0.3)+6*(3*0.25+3*2+1.1*0.4))
}

func TestExecuteSparsePrimitives(t *testing.T) {
	t.Parallel()
	builder := tensor.NewBuilder()
	input := builder.Input("input", dtype.F32, tensor.MustShape(4, 2))
	transformed := builder.FWHT(input)
	indices := builder.TopK(transformed, 2)
	table := builder.Input("table", dtype.F32, tensor.MustShape(2, 4))
	gathered := builder.GatherLast(table, indices)
	query := builder.Input("query", dtype.F32, tensor.MustShape(1, 1, 2))
	key := builder.Input("key", dtype.F32, tensor.MustShape(1, 1, 4))
	value := builder.Input("value", dtype.F32, tensor.MustShape(1, 1, 4))
	attention := builder.SparseAttentionWithOffset(query, key, value, indices, 1, false, 0)
	causalAttention := builder.SparseAttentionWithOffset(query, key, value, indices, 1, true, 0)
	testcheck.NoError(t, builder.Err())
	results := testcheck.Must(Execute(
		[]*tensor.Tensor{transformed, indices, gathered, attention, causalAttention},
		map[*tensor.Tensor]Value{
			input: {Shape: input.Shape, Data: []float32{1, 2, 3, 4, 4, 3, 2, 1}},
			table: {Shape: table.Shape, Data: []float32{10, 11, 20, 21, 30, 31, 40, 41}},
			query: {Shape: query.Shape, Data: []float32{1, 1}},
			key:   {Shape: key.Shape, Data: []float32{0, 1, 2, 3}},
			value: {Shape: value.Shape, Data: []float32{10, 20, 30, 40}},
		},
	))(t)
	for name, test := range map[string]struct {
		got  []float32
		want []float32
	}{
		"fwht":   {results[transformed].Data, []float32{5, -1, -2, 0, 5, 1, 2, 0}},
		"top-k":  {results[indices].Data, []float32{0, 3, 0, 2}},
		"gather": {results[gathered].Data, []float32{10, 11, 40, 41, 10, 11, 30, 31}},
	} {
		if !reflect.DeepEqual(test.got, test.want) {
			t.Fatalf("%s = %v, want %v", name, test.got, test.want)
		}
	}
	wantAttention := []float32{
		float32((10 + 40*math.Exp(3)) / (1 + math.Exp(3))),
		float32((10 + 30*math.Exp(2)) / (1 + math.Exp(2))),
	}
	// Float64 scores, exponentials, sum and weighted sum of two keys, stored once; the want's float64 expression
	// stored once. The weights sum to one: the largest value, 40, bounds the terms.
	testcheck.RequireRounded(t, "SparseAttention", results[attention].Data, wantAttention, 1+1, 2*(2+2+2+2), 40)
	if got := results[causalAttention].Data; !reflect.DeepEqual(got, []float32{10, 10}) {
		t.Fatalf("causal SparseAttention = %v, want [10 10]", got)
	}
}

func TestExecuteGatherLastRejectsFractionalIndex(t *testing.T) {
	builder := tensor.NewBuilder()
	input := builder.Input("input", dtype.F32, tensor.MustShape(2, 2))
	indices := builder.Input("indices", dtype.F32, tensor.MustShape(1))
	output := builder.GatherLast(input, indices)
	_, err := Execute([]*tensor.Tensor{output}, map[*tensor.Tensor]Value{
		input:   {Shape: input.Shape, Data: []float32{1, 2, 3, 4}},
		indices: {Shape: indices.Shape, Data: []float32{0.5}},
	})
	if err == nil {
		t.Fatal("fractional gather index was accepted")
	}
}

func TestExecuteGatedDeltaNetRepeatInterleave(t *testing.T) {
	builder := tensor.NewBuilder()
	q := builder.Input("q", dtype.F32, tensor.MustShape(2, 2, 1, 1))
	k := builder.Input("k", dtype.F32, tensor.MustShape(2, 2, 1, 1))
	v := builder.Input("v", dtype.F32, tensor.MustShape(2, 4, 1, 1))
	gate := builder.Input("gate", dtype.F32, tensor.MustShape(1, 4, 1, 1))
	beta := builder.Input("beta", dtype.F32, tensor.MustShape(1, 4, 1, 1))
	state := builder.Input("state", dtype.F32, tensor.MustShape(2, 2, 4, 1))
	cyclic := builder.GatedDeltaNet(q, k, v, gate, beta, state)
	interleaved := builder.GatedDeltaNetRepeatInterleave(q, k, v, gate, beta, state)
	testcheck.NoError(t, builder.Err())
	qValue, _ := NewValue(q.Shape, []float32{1, 0, 0, 1})
	kValue, _ := NewValue(k.Shape, []float32{1, 0, 1, 0})
	vValue, _ := NewValue(v.Shape, []float32{1, 1, 1, 1, 1, 1, 1, 1})
	gateValue, _ := NewValue(gate.Shape, make([]float32, 4))
	betaValue, _ := NewValue(beta.Shape, []float32{1, 1, 1, 1})
	stateValue, _ := NewValue(state.Shape, make([]float32, 16))
	results := testcheck.Must(Execute([]*tensor.Tensor{cyclic, interleaved}, map[*tensor.Tensor]Value{
		q: qValue, k: kValue, v: vValue, gate: gateValue,
		beta: betaValue, state: stateValue,
	}))(t)
	scale := float32(1 / math.Sqrt(2))
	// The state and read-out on ones and zeros are exact; each output is the stored scale times one, bit for bit.
	if want := []float32{scale, scale, scale, scale, 0, 0, 0, 0}; !slices.Equal(results[interleaved].Data[:8], want) {
		t.Fatalf("repeat-interleave output = %v, want %v", results[interleaved].Data[:8], want)
	}
	if reflect.DeepEqual(results[cyclic].Data[:8], results[interleaved].Data[:8]) {
		t.Fatal("cyclic and repeat-interleave head mapping unexpectedly match")
	}
}

func TestExecuteQwen35LayoutOperations(t *testing.T) {
	builder := tensor.NewBuilder()
	input := builder.Input("input", dtype.F32, tensor.MustShape(8, 2))
	query := builder.GroupSlice(input, 0, 2, 2, 4)
	gate := builder.GroupSlice(input, 2, 2, 2, 4)
	transposed := builder.Transpose2D(input)
	state := builder.Input("state", dtype.F32, tensor.MustShape(1, 8))
	convInput := builder.Concat(state, transposed, 0)
	slice := builder.FlatSlice(convInput, 3, 5)
	testcheck.NoError(t, builder.Err())
	inputValue, _ := NewValue(input.Shape, []float32{
		0, 1, 2, 3, 4, 5, 6, 7,
		10, 11, 12, 13, 14, 15, 16, 17,
	})
	stateValue, _ := NewValue(state.Shape, []float32{
		-1, -2, -3, -4, -5, -6, -7, -8,
	})
	results := testcheck.Must(Execute(
		[]*tensor.Tensor{query, gate, transposed, convInput, slice},
		map[*tensor.Tensor]Value{input: inputValue, state: stateValue},
	))(t)
	assertEqual := func(name string, got, want []float32) {
		t.Helper()
		if len(got) != len(want) {
			t.Fatalf("%s length = %d, want %d", name, len(got), len(want))
		}
		for index := range want {
			if got[index] != want[index] {
				t.Fatalf("%s[%d] = %v, want %v", name, index, got[index], want[index])
			}
		}
	}
	assertEqual("query", results[query].Data, []float32{0, 1, 4, 5, 10, 11, 14, 15})
	assertEqual("gate", results[gate].Data, []float32{2, 3, 6, 7, 12, 13, 16, 17})
	assertEqual("transpose", results[transposed].Data, []float32{
		0, 10, 1, 11, 2, 12, 3, 13, 4, 14, 5, 15, 6, 16, 7, 17,
	})
	assertEqual("concat", results[convInput].Data, []float32{
		-1, 0, 10, -2, 1, 11, -3, 2, 12, -4, 3, 13,
		-5, 4, 14, -6, 5, 15, -7, 6, 16, -8, 7, 17,
	})
	assertEqual("flat slice", results[slice].Data, []float32{-2, 1, 11, -3, 2})
}

func TestExecuteAttentionALiBiMatchesLlamaSlope(t *testing.T) {
	builder := tensor.NewBuilder()
	query := builder.Input("query", dtype.F32, tensor.MustShape(1, 1, 1))
	key := builder.Input("key", dtype.F32, tensor.MustShape(1, 1, 2))
	value := builder.Input("value", dtype.F32, tensor.MustShape(1, 1, 2))
	output := builder.AttentionWithOptions(query, key, value, tensor.AttentionOptions{Scale: 1, MaxALiBiBias: 2, Causal: true, QueryStart: 1})
	testcheck.NoError(t, builder.Err())
	queryValue, _ := NewValue(query.Shape, []float32{0})
	keyValue, _ := NewValue(key.Shape, []float32{0, 0})
	valueValue, _ := NewValue(value.Shape, []float32{1, 3})
	results := testcheck.Must(Execute([]*tensor.Tensor{output}, map[*tensor.Tensor]Value{
		query: queryValue, key: keyValue, value: valueValue,
	}))(t)
	older := math.Exp(-0.25) // one-token distance times the single-head 2^-2 slope
	want := float32((older + 3) / (older + 1))
	// Float64 slope, scores, exponentials, sum and weighted sum of two, stored once; the want stored once.
	testcheck.RequireRounded(t, "ALiBi attention", results[output].Data, []float32{want}, 1+1, 2*(3+2+2+2), 3)
}

func TestExecuteMoETopKNormalization(t *testing.T) {
	builder := tensor.NewBuilder()
	input := builder.Input("input", dtype.F32, tensor.MustShape(2, 1))
	router := builder.Input("router", dtype.F32, tensor.MustShape(2, 2))
	gate := builder.Input("gate", dtype.F32, tensor.MustShape(2, 1, 2))
	up := builder.Input("up", dtype.F32, tensor.MustShape(2, 1, 2))
	down := builder.Input("down", dtype.F32, tensor.MustShape(1, 2, 2))
	output := builder.MoEWithOptions(input, router, up, down, tensor.MoEOptions{Gate: gate, TopK: 2, NormalizeTopKProb: true, Scale: 1, Routing: tensor.MoERoutingSoftmax, Activation: tensor.MoEActivationSiLU, ExpertIndexDivisor: 1})
	testcheck.NoError(t, builder.Err())
	values := func(shape tensor.Shape, data []float32) Value {
		value := testcheck.Must(NewValue(shape, data))(t)
		return value
	}
	results := testcheck.Must(Execute([]*tensor.Tensor{output}, map[*tensor.Tensor]Value{
		input:  values(input.Shape, []float32{1, 0}),
		router: values(router.Shape, []float32{1, 0, 0, 0}),
		gate:   values(gate.Shape, []float32{1, 0, 2, 0}),
		up:     values(up.Shape, []float32{1, 0, 1, 0}),
		down:   values(down.Shape, []float32{1, 2, 3, 4}),
	}))(t)
	p0 := math.Exp(1) / (math.Exp(1) + 1)
	p1 := 1 - p0
	wantActivation0 := 1 / (1 + math.Exp(-1))
	wantActivation1 := 2 / (1 + math.Exp(-2))
	want := []float32{
		float32(p0*wantActivation0 + p1*3*wantActivation1),
		float32(p0*2*wantActivation0 + p1*4*wantActivation1),
	}
	// Float64 routing, activations and weighted sum, stored once; the want's float64 expression stored once. The
	// largest terms: the second output's 2*silu(1) and 4*silu(2), the weights summing to one.
	testcheck.RequireRounded(t, "MoE output", results[output].Data, want, 1+1, 2*moeFloat64Roundings, 4*2)
}

func TestExecuteUngatedMoE(t *testing.T) {
	builder := tensor.NewBuilder()
	input := builder.Input("input", dtype.F32, tensor.MustShape(2, 1))
	router := builder.Input("router", dtype.F32, tensor.MustShape(2, 2))
	up := builder.Input("up", dtype.F32, tensor.MustShape(2, 1, 2))
	down := builder.Input("down", dtype.F32, tensor.MustShape(1, 2, 2))
	output := builder.MoEWithOptions(input, router, up, down, tensor.MoEOptions{TopK: 2, NormalizeTopKProb: true, Scale: 1, Routing: tensor.MoERoutingSoftmax, Activation: tensor.MoEActivationSiLU, ExpertIndexDivisor: 1})
	testcheck.NoError(t, builder.Err())
	values := func(shape tensor.Shape, data []float32) Value {
		value := testcheck.Must(NewValue(shape, data))(t)
		return value
	}
	results := testcheck.Must(Execute([]*tensor.Tensor{output}, map[*tensor.Tensor]Value{
		input:  values(input.Shape, []float32{1, 0}),
		router: values(router.Shape, []float32{1, 0, 0, 0}),
		up:     values(up.Shape, []float32{1, 0, 2, 0}),
		down:   values(down.Shape, []float32{1, 2, 3, 4}),
	}))(t)
	p0 := math.Exp(1) / (math.Exp(1) + 1)
	p1 := 1 - p0
	wantActivation0 := 1 / (1 + math.Exp(-1))
	wantActivation1 := 2 / (1 + math.Exp(-2))
	want := []float32{
		float32(p0*wantActivation0 + p1*3*wantActivation1),
		float32(p0*2*wantActivation0 + p1*4*wantActivation1),
	}
	testcheck.RequireRounded(t, "ungated MoE output", results[output].Data, want, 1+1, 2*moeFloat64Roundings, 4*2)
}

func TestExecuteUngatedMoEWithSelectionBias(t *testing.T) {
	builder := tensor.NewBuilder()
	input := builder.Input("input", dtype.F32, tensor.MustShape(2, 1))
	router := builder.Input("router", dtype.F32, tensor.MustShape(2, 2))
	up := builder.Input("up", dtype.F32, tensor.MustShape(2, 1, 2))
	down := builder.Input("down", dtype.F32, tensor.MustShape(1, 2, 2))
	bias := builder.Input("bias", dtype.F32, tensor.MustShape(2))
	output := builder.MoEWithOptions(input, router, up, down, tensor.MoEOptions{SelectionBias: bias, TopK: 1, NormalizeTopKProb: true, Scale: 1, Routing: tensor.MoERoutingSoftmax, Activation: tensor.MoEActivationSiLU, ExpertIndexDivisor: 1})
	testcheck.NoError(t, builder.Err())
	values := func(shape tensor.Shape, data []float32) Value {
		value := testcheck.Must(NewValue(shape, data))(t)
		return value
	}
	results := testcheck.Must(Execute([]*tensor.Tensor{output}, map[*tensor.Tensor]Value{
		input:  values(input.Shape, []float32{1, 0}),
		router: values(router.Shape, []float32{1, 0, 0, 0}),
		up:     values(up.Shape, []float32{1, 0, 2, 0}),
		down:   values(down.Shape, []float32{1, 2, 3, 4}),
		bias:   values(bias.Shape, []float32{-1, 1}),
	}))(t)
	activation := 2 / (1 + math.Exp(-2))
	want := []float32{float32(3 * activation), float32(4 * activation)}
	testcheck.RequireRounded(t, "biased ungated MoE output", results[output].Data, want, 1+1, 2*moeFloat64Roundings, 4*2)
}

func TestExecuteReLUMoEWithRouterInput(t *testing.T) {
	builder := tensor.NewBuilder()
	input := builder.Input("input", dtype.F32, tensor.MustShape(2, 1))
	routerInput := builder.Input("router-input", dtype.F32, tensor.MustShape(2, 1))
	router := builder.Input("router", dtype.F32, tensor.MustShape(2, 2))
	gate := builder.Input("gate", dtype.F32, tensor.MustShape(2, 1, 2))
	up := builder.Input("up", dtype.F32, tensor.MustShape(2, 1, 2))
	down := builder.Input("down", dtype.F32, tensor.MustShape(1, 2, 2))
	output := builder.MoEWithOptions(
		input, router, up, down, tensor.MoEOptions{RouterInput: routerInput, Gate: gate, TopK: 1, NormalizeTopKProb: true, Scale: 1, Routing: tensor.MoERoutingSoftmax, Activation: tensor.MoEActivationReLU, ExpertIndexDivisor: 1})

	testcheck.NoError(t, builder.Err())
	values := func(shape tensor.Shape, data []float32) Value {
		value := testcheck.Must(NewValue(shape, data))(t)
		return value
	}
	results := testcheck.Must(Execute([]*tensor.Tensor{output}, map[*tensor.Tensor]Value{
		input:       values(input.Shape, []float32{-2, 1}),
		routerInput: values(routerInput.Shape, []float32{1, 0}),
		router:      values(router.Shape, []float32{1, 0, 0, 0}),
		gate:        values(gate.Shape, []float32{0, 1, 0, 0}),
		up:          values(up.Shape, []float32{0, 2, 0, 0}),
		down:        values(down.Shape, []float32{3, 4, 0, 0}),
	}))(t)
	// One expert selected and normalized to weight one; a ReLU of whole numbers: exact.
	if want := []float32{6, 8}; !slices.Equal(results[output].Data, want) {
		t.Fatalf("ReLU MoE output = %v, want %v", results[output].Data, want)
	}
}

func TestExecuteGroupedMoEWithRouterInput(t *testing.T) {
	builder := tensor.NewBuilder()
	input := builder.Input("input", dtype.F32, tensor.MustShape(2, 1))
	routerInput := builder.Input("router-input", dtype.F32, tensor.MustShape(2, 1))
	router := builder.Input("router", dtype.F32, tensor.MustShape(2, 4))
	gate := builder.Input("gate", dtype.F32, tensor.MustShape(2, 1, 2))
	up := builder.Input("up", dtype.F32, tensor.MustShape(2, 1, 2))
	down := builder.Input("down", dtype.F32, tensor.MustShape(1, 2, 2))
	output := builder.MoEWithOptions(
		input, router, up, down, tensor.MoEOptions{RouterInput: routerInput, Gate: gate, TopK: 1, NormalizeTopKProb: true, Scale: 1, Routing: tensor.MoERoutingSoftmax, Activation: tensor.MoEActivationSiLU, ExpertIndexDivisor: 2})

	value := func(shape tensor.Shape, data []float32) Value {
		result := testcheck.Must(NewValue(shape, data))(t)
		return result
	}
	results := testcheck.Must(Execute([]*tensor.Tensor{output}, map[*tensor.Tensor]Value{
		input:       value(input.Shape, []float32{1, 2}),
		routerInput: value(routerInput.Shape, []float32{1, 0}),
		router:      value(router.Shape, []float32{0, 0, 1, 0, 3, 0, 2, 0}),
		gate:        value(gate.Shape, []float32{1, 0, 2, 0}),
		up:          value(up.Shape, []float32{0, 1, 0, 2}),
		down:        value(down.Shape, []float32{3, 4, 5, 6}),
	}))(t)
	activation := float32(2 / (1 + math.Exp(-2)))
	want := []float32{20 * activation, 24 * activation}
	// The executor's float64 work stored once; the test stores the activation and multiplies (two).
	testcheck.RequireRounded(t, "grouped MoE output", results[output].Data, want, 1+2, 2*moeFloat64Roundings, 24*2)
}

func TestExecuteGELUMoE(t *testing.T) {
	builder := tensor.NewBuilder()
	input := builder.Input("input", dtype.F32, tensor.MustShape(2, 1))
	router := builder.Input("router", dtype.F32, tensor.MustShape(2, 1))
	gate := builder.Input("gate", dtype.F32, tensor.MustShape(2, 1, 1))
	up := builder.Input("up", dtype.F32, tensor.MustShape(2, 1, 1))
	down := builder.Input("down", dtype.F32, tensor.MustShape(1, 2, 1))
	output := builder.MoEWithOptions(input, router, up, down, tensor.MoEOptions{Gate: gate, TopK: 1, NormalizeTopKProb: true, Scale: 1, Routing: tensor.MoERoutingSoftmax, Activation: tensor.MoEActivationGELU, ExpertIndexDivisor: 1})
	value := func(shape tensor.Shape, data []float32) Value {
		result := testcheck.Must(NewValue(shape, data))(t)
		return result
	}
	results := testcheck.Must(Execute([]*tensor.Tensor{output}, map[*tensor.Tensor]Value{
		input:  value(input.Shape, []float32{1, 2}),
		router: value(router.Shape, []float32{0, 0}),
		gate:   value(gate.Shape, []float32{1, 0}),
		up:     value(up.Shape, []float32{0, 1}),
		down:   value(down.Shape, []float32{3, 4}),
	}))(t)
	gateDot := float16Round(1)
	wantActivation := float16Round(float32(hostmath.GELUTanh(float64(gateDot)))) * 2
	want := []float32{3 * wantActivation, 4 * wantActivation}
	// The executor's float64 work stored once; the test's float16-rounded activation is exact in float32, and its
	// doubling and products (one rounding) are float32. The largest term: 4 * 2 * gelu(1).
	testcheck.RequireRounded(t, "GELU MoE output", results[output].Data, want, 1+1, moeFloat64Roundings, 4*2)
}

func TestExecuteGELUMoEExpertScale(t *testing.T) {
	builder := tensor.NewBuilder()
	input := builder.Input("input", dtype.F32, tensor.MustShape(1, 1))
	router := builder.Input("router", dtype.F32, tensor.MustShape(1, 1))
	gate := builder.Input("gate", dtype.F32, tensor.MustShape(1, 1, 1))
	up := builder.Input("up", dtype.F32, tensor.MustShape(1, 1, 1))
	down := builder.Input("down", dtype.F32, tensor.MustShape(1, 1, 1))
	scale := builder.Input("scale", dtype.F32, tensor.MustShape(1))
	output := builder.MoEWithOptions(
		input, router, up, down, tensor.MoEOptions{RouterInput: input, Gate: gate, ExpertScale: scale, TopK: 1, NormalizeTopKProb: true, Scale: 1, Routing: tensor.MoERoutingSoftmax, Activation: tensor.MoEActivationGELU, ExpertIndexDivisor: 1})

	makeValue := func(shape tensor.Shape, data []float32) Value {
		result := testcheck.Must(NewValue(shape, data))(t)
		return result
	}
	feeds := map[*tensor.Tensor]Value{
		input:  makeValue(input.Shape, []float32{1}),
		router: makeValue(router.Shape, []float32{0}),
		gate:   makeValue(gate.Shape, []float32{1}),
		up:     makeValue(up.Shape, []float32{1}),
		down:   makeValue(down.Shape, []float32{3}),
		scale:  makeValue(scale.Shape, []float32{2}),
	}
	results := testcheck.Must(Execute([]*tensor.Tensor{output}, feeds))(t)
	gelu := moeGELU(1)
	want := float32(6 * gelu)
	testcheck.RequireRounded(t, "scaled GELU MoE", results[output].Data, []float32{want}, 1+1, 2*moeFloat64Roundings, 6)
}

func TestExecuteRoPEMulti(t *testing.T) {
	// Explicit coordinate schedules distinguish contiguous MRoPE from IMRoPE.
	// Exhausted interleaved sections use the extra coordinate; sectors wrap.
	for _, tc := range []struct {
		name        string
		interleaved bool
		sections    [4]int32
		axes        []int
	}{
		{"contiguous", false, [4]int32{2, 2, 2, 2}, []int{0, 0, 1, 1}},
		{"interleaved", true, [4]int32{2, 2, 2, 2}, []int{0, 1, 2, 0}},
		{"extra and wrap", true, [4]int32{1, 1, 1, 1}, []int{0, 1, 2, 3, 0, 1, 2, 3}},
		{"uneven", true, [4]int32{3, 1, 2, 0}, []int{0, 1, 2, 0, 3, 2, 0, 1}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			builder := tensor.NewBuilder()
			rotary := 2 * len(tc.axes)
			// Include an unrotated pair and a text token with equal coordinates.
			input := builder.Input("input", dtype.F32, tensor.MustShape(uint64(rotary+2), 1, 2))
			positions := [4][]uint32{{1, 5}, {2, 5}, {3, 5}, {4, 5}}
			options := tensor.RoPEOptions{
				MultiPositions: &positions, Sections: tc.sections, InterleavedSections: tc.interleaved,
				RotaryDimensions: uint32(rotary), FrequencyBase: 10000, FrequencyScale: 0.25,
			}
			output := builder.RoPEWithOptions(input, options)
			testcheck.NoError(t, builder.Err())
			data := make([]float32, 2*(rotary+2))
			for i := range data {
				data[i] = float32(i+1) / float32(len(data))
			}
			inputValue := testcheck.Must(NewValue(input.Shape, data))(t)
			results := testcheck.Must(Execute([]*tensor.Tensor{output}, map[*tensor.Tensor]Value{input: inputValue}))(t)
			want := append([]float32(nil), data...)
			for token := range positions[0] {
				for pair, axis := range tc.axes {
					theta := float64(positions[axis][token]) * float64(options.FrequencyScale) * math.Pow(float64(options.FrequencyBase), -2*float64(pair)/float64(rotary))
					cosine, sine := float32(math.Cos(theta)), float32(math.Sin(theta))
					first := token*(rotary+2) + pair*2
					want[first] = data[first]*cosine - data[first+1]*sine
					want[first+1] = data[first]*sine + data[first+1]*cosine
				}
			}
			// The executor's angle, stored cosine and sine and float32 rotation, in its order: bit for bit.
			if !slices.Equal(results[output].Data, want) {
				t.Fatalf("RoPEMulti output = %v, want %v", results[output].Data, want)
			}
		})
	}
}

func TestExecuteMulMatGGMLSemantics(t *testing.T) {
	builder := tensor.NewBuilder()
	left := builder.Input("weights", dtype.F32, tensor.MustShape(3, 2))
	right := builder.Input("input", dtype.F32, tensor.MustShape(3, 2))
	output := builder.MulMat(left, right)
	testcheck.NoError(t, builder.Err())
	leftValue, _ := NewValue(left.Shape, []float32{
		1, 2, 3,
		4, 5, 6,
	})
	rightValue, _ := NewValue(right.Shape, []float32{
		1, 0, 0,
		0, 1, 0,
	})
	results := testcheck.Must(Execute([]*tensor.Tensor{output}, map[*tensor.Tensor]Value{
		left:  leftValue,
		right: rightValue,
	}))(t)
	want := []float32{1, 4, 2, 5}
	got := results[output].Data
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("result[%d] = %v, want %v", i, got[i], want[i])
		}
	}
}

func TestExecuteEmbeddingWeightedNormAndSwiGLU(t *testing.T) {
	builder := tensor.NewBuilder()
	table := builder.Input("table", dtype.F32, tensor.MustShape(4, 3))
	weight := builder.Input("weight", dtype.F32, tensor.MustShape(4))
	up := builder.Input("up", dtype.F32, tensor.MustShape(4, 2))
	embedding := builder.GetRows(table, []uint32{2, 0})
	output := builder.SwiGLU(builder.WeightedRMSNorm(embedding, weight, 1e-5), up)
	testcheck.NoError(t, builder.Err())
	tableValue, _ := NewValue(table.Shape, []float32{
		1, 2, 3, 4,
		5, 6, 7, 8,
		9, 10, 11, 12,
	})
	weightValue, _ := NewValue(weight.Shape, []float32{1, 2, 3, 4})
	upValue, _ := NewValue(up.Shape, []float32{1, 1, 1, 1, 2, 2, 2, 2})
	results := testcheck.Must(Execute([]*tensor.Tensor{embedding, output}, map[*tensor.Tensor]Value{
		table:  tableValue,
		weight: weightValue,
		up:     upValue,
	}))(t)
	wantEmbedding := []float32{9, 10, 11, 12, 1, 2, 3, 4}
	for i, want := range wantEmbedding {
		if results[embedding].Data[i] != want {
			t.Fatalf("embedding[%d] = %v, want %v", i, results[embedding].Data[i], want)
		}
	}
	if len(results[output].Data) != 8 {
		t.Fatalf("output length = %d", len(results[output].Data))
	}
}

func TestExecuteRoPENeoX(t *testing.T) {
	builder := tensor.NewBuilder()
	input := builder.Input("input", dtype.F32, tensor.MustShape(4, 1, 2))
	output := builder.RoPEWithOptions(input, tensor.RoPEOptions{Layout: tensor.RoPELayoutNeoX, Positions: []uint32{0, 1}, RotaryDimensions: 4, FrequencyBase: 10000, FrequencyScale: 1})
	testcheck.NoError(t, builder.Err())
	inputValue, _ := NewValue(input.Shape, []float32{
		1, 2, 3, 4,
		1, 2, 3, 4,
	})
	results := testcheck.Must(Execute([]*tensor.Tensor{output}, map[*tensor.Tensor]Value{input: inputValue}))(t)
	got := results[output].Data
	for i, want := range []float32{1, 2, 3, 4} {
		if got[i] != want {
			t.Fatalf("position-zero value[%d] = %v, want %v", i, got[i], want)
		}
	}
	cosine := float32(math.Cos(1))
	sine := float32(math.Sin(1))
	want := []float32{
		1*cosine - 3*sine,
		2*float32(math.Cos(0.01)) - 4*float32(math.Sin(0.01)),
		1*sine + 3*cosine,
		2*float32(math.Sin(0.01)) + 4*float32(math.Cos(0.01)),
	}
	// Both sides store a cosine and a sine (one rounding each) and make two products and a sum (three); the
	// executor's angle 10000^(-1/2) is float64 (two roundings). The largest pair: 2 and 4.
	testcheck.RequireRounded(t, "position-one value", got[4:], want, 2*(1+3), 2+2, 2+4)
}

func TestExecuteRoPENormal(t *testing.T) {
	builder := tensor.NewBuilder()
	input := builder.Input("input", dtype.F32, tensor.MustShape(4, 1, 2))
	output := builder.RoPEWithOptions(input, tensor.RoPEOptions{Layout: tensor.RoPELayoutNormal, Positions: []uint32{0, 1}, RotaryDimensions: 4, FrequencyBase: 10000, FrequencyScale: 1})
	feed := testcheck.Must(NewValue(input.Shape, []float32{
		1, 2, 3, 4,
		1, 2, 3, 4,
	}))(t)
	results := testcheck.Must(Execute([]*tensor.Tensor{output}, map[*tensor.Tensor]Value{input: feed}))(t)
	got := results[output].Data
	want := []float32{
		1, 2, 3, 4,
		-1.1426396, 1.9220756, 2.9598503, 4.0297995,
	}
	// The want is a float32 rotation like the executor's, printed: its cosine and sine stored, two products and a
	// sum, on each side; the float64 angle and functions (four). The largest pair: 3 and 4.
	testcheck.RequireRounded(t, "normal RoPE value", got, want, 2*(1+3), 2*4, 3+4)
}

func TestExecuteYaRNRoPEAppliesMagnitudeAndFrequencyBlend(t *testing.T) {
	builder := tensor.NewBuilder()
	input := builder.Input("input", dtype.F32, tensor.MustShape(4, 1, 1))
	yarn := builder.RoPEWithOptions(input, tensor.RoPEOptions{
		Layout: tensor.RoPELayoutNeoX, Positions: []uint32{17}, RotaryDimensions: 4,
		OriginalContext: 8, FrequencyBase: 10_000, FrequencyScale: 0.25,
		YaRN: true, ExtFactor: 1, AttentionFactor: 1, BetaFast: 32, BetaSlow: 1,
	})
	linear := builder.RoPEWithOptions(input, tensor.RoPEOptions{Layout: tensor.RoPELayoutNeoX, Positions: []uint32{17}, RotaryDimensions: 4, FrequencyBase: 10_000, FrequencyScale: 0.25})
	feed, _ := NewValue(input.Shape, []float32{1, 2, 3, 4})
	results := testcheck.Must(Execute([]*tensor.Tensor{yarn, linear}, map[*tensor.Tensor]Value{input: feed}))(t)
	var differs bool
	for index, value := range results[yarn].Data {
		if math.IsNaN(float64(value)) || math.IsInf(float64(value), 0) {
			t.Fatalf("YaRN output[%d] is non-finite", index)
		}
		// Both rotate the same input by float32 products; they differ only if YaRN moved a value past the rounding
		// of two such rotations of the pair (1, 3) or (2, 4).
		differs = differs || math.Abs(float64(value-results[linear].Data[index])) > testcheck.MixedRoundingBound(2*(1+3), 2*4, 2+4)
	}
	if !differs {
		t.Fatal("YaRN output equals pure linear interpolation")
	}
}

func TestExecuteCausalGroupedQueryAttention(t *testing.T) {
	builder := tensor.NewBuilder()
	query := builder.Input("query", dtype.F32, tensor.MustShape(2, 2, 2))
	key := builder.Input("key", dtype.F32, tensor.MustShape(2, 1, 2))
	value := builder.Input("value", dtype.F32, tensor.MustShape(2, 1, 2))
	output := builder.AttentionWithOptions(query, key, value, tensor.AttentionOptions{Scale: 1, Causal: true})
	testcheck.NoError(t, builder.Err())
	queryValue, _ := NewValue(query.Shape, make([]float32, 8))
	keyValue, _ := NewValue(key.Shape, make([]float32, 4))
	valueValue, _ := NewValue(value.Shape, []float32{1, 2, 3, 4})
	results := testcheck.Must(Execute([]*tensor.Tensor{output}, map[*tensor.Tensor]Value{
		query: queryValue,
		key:   keyValue,
		value: valueValue,
	}))(t)
	want := []float32{
		1, 2, 1, 2,
		2, 3, 2, 3,
	}
	for i := range want {
		if results[output].Data[i] != want[i] {
			t.Fatalf("attention[%d] = %v, want %v", i, results[output].Data[i], want[i])
		}
	}
}

func TestImageWindowsDoNotReadOtherBlocks(t *testing.T) {
	const width = 96
	b := tensor.NewBuilder()
	b.SetMulMatCompute(tensor.MulMatComputeMMQ)
	shape := tensor.MustShape(width, 1, 3)
	q := b.Input("query", dtype.F32, shape)
	v := b.Input("values", dtype.F32, shape)
	blocks := b.Input("windows", dtype.F32, tensor.MustShape(3))
	out := b.AttentionWithOptions(q, q, v, tensor.AttentionOptions{BlockIDs: blocks, NonCausalFlash: true, Scale: 1})
	testcheck.NoError(t, b.Err())
	// Zero scores give equal weights within each window, including its future keys.
	values := make([]float32, 3*width)
	values[0], values[width], values[2*width] = 2, 6, 16
	result := testcheck.Must(Execute([]*tensor.Tensor{out}, map[*tensor.Tensor]Value{
		q:      {Shape: shape, Data: make([]float32, len(values))},
		v:      {Shape: shape, Data: values},
		blocks: {Shape: blocks.Shape, Data: []float32{0, 0, 1}},
	}))(t)
	for row, want := range []float32{4, 4, 16} {
		if got := result[out].Data[row*width]; got != want {
			t.Errorf("row %d got %g want %g", row, got, want)
		}
	}
}

func TestExecuteWindowAttentionWithBidirectionalBlocks(t *testing.T) {
	builder := tensor.NewBuilder()
	shape := tensor.MustShape(1, 1, 5)
	query := builder.Input("query", dtype.F32, shape)
	key := builder.Input("key", dtype.F32, shape)
	value := builder.Input("value", dtype.F32, shape)
	blocks := builder.Input("blocks", dtype.F32, tensor.MustShape(5))
	output := builder.AttentionWithOptions(
		query, key, value, tensor.AttentionOptions{BlockIDs: blocks, Scale: 1, Causal: true, QueryStart: 0, Window: 3})

	testcheck.NoError(t, builder.Err())
	results := testcheck.Must(Execute([]*tensor.Tensor{output}, map[*tensor.Tensor]Value{
		query:  {Shape: shape, Data: make([]float32, 5)},
		key:    {Shape: shape, Data: make([]float32, 5)},
		value:  {Shape: shape, Data: []float32{1, 2, 4, 8, 16}},
		blocks: {Shape: blocks.Shape, Data: []float32{-1, 0, 0, -1, -1}},
	}))(t)
	want := []float32{1, 7.0 / 3, 7.0 / 3, 14.0 / 3, 28.0 / 3}
	// Equal scores: float64 weights of one over at most three keys and their weighted sum (three roundings each
	// way), stored once; the constant stored once. The largest values summed: 4 + 8 + 16.
	testcheck.RequireRounded(t, "block attention", results[output].Data, want, 1+1, attentionFloat64Roundings(3), 4+8+16)
}

func TestExecuteAttentionSinksAddHiddenLogit(t *testing.T) {
	builder := tensor.NewBuilder()
	query := builder.Input("query", dtype.F32, tensor.MustShape(1, 1, 1))
	key := builder.Input("key", dtype.F32, tensor.MustShape(1, 1, 2))
	value := builder.Input("value", dtype.F32, tensor.MustShape(1, 1, 2))
	sinks := builder.Input("sinks", dtype.F32, tensor.MustShape(1))
	output := builder.AttentionWithOptions(query, key, value, tensor.AttentionOptions{Sinks: sinks, Scale: 1, Causal: false, QueryStart: 0})
	results := testcheck.Must(Execute([]*tensor.Tensor{output}, map[*tensor.Tensor]Value{
		query: {Shape: query.Shape, Data: []float32{0}},
		key:   {Shape: key.Shape, Data: []float32{0, 0}},
		value: {Shape: value.Shape, Data: []float32{2, 4}},
		sinks: {Shape: sinks.Shape, Data: []float32{float32(math.Log(2))}},
	}))(t)
	// The sink's log 2 stored (one rounding: exp of it moves by its relative error) and the float64 softmax of
	// three logits stored once.
	testcheck.RequireRounded(t, "sink attention", results[output].Data, []float64{1.5}, 1+1, attentionFloat64Roundings(3), 2+4)
}

func TestExecuteRepeatHeads(t *testing.T) {
	builder := tensor.NewBuilder()
	input := builder.Input("input", dtype.F32, tensor.MustShape(2, 1, 2))
	output := builder.RepeatHeads(input, 3)
	results := testcheck.Must(Execute([]*tensor.Tensor{output}, map[*tensor.Tensor]Value{
		input: {Shape: input.Shape, Data: []float32{1, 2, 3, 4}},
	}))(t)
	want := []float32{1, 2, 1, 2, 1, 2, 3, 4, 3, 4, 3, 4}
	for index := range want {
		if results[output].Data[index] != want[index] {
			t.Fatalf("RepeatHeads[%d] = %v, want %v", index, results[output].Data[index], want[index])
		}
	}
}

func TestExecuteSigmoidMoEUsesBiasOnlyForSelection(t *testing.T) {
	builder := tensor.NewBuilder()
	input := builder.Input("input", dtype.F32, tensor.MustShape(1, 1))
	router := builder.Input("router", dtype.F32, tensor.MustShape(1, 2))
	gate := builder.Input("gate", dtype.F32, tensor.MustShape(1, 1, 2))
	up := builder.Input("up", dtype.F32, tensor.MustShape(1, 1, 2))
	down := builder.Input("down", dtype.F32, tensor.MustShape(1, 1, 2))
	bias := builder.Input("bias", dtype.F32, tensor.MustShape(2))
	output := builder.MoEWithOptions(input, router, up, down, tensor.MoEOptions{Gate: gate, SelectionBias: bias, TopK: 1, NormalizeTopKProb: true, Scale: 1, Routing: tensor.MoERoutingSigmoid, Activation: tensor.MoEActivationSiLU, ExpertIndexDivisor: 1})
	results := testcheck.Must(Execute([]*tensor.Tensor{output}, map[*tensor.Tensor]Value{
		input:  {Shape: input.Shape, Data: []float32{1}},
		router: {Shape: router.Shape, Data: []float32{2, 1}},
		gate:   {Shape: gate.Shape, Data: []float32{1, 2}},
		up:     {Shape: up.Shape, Data: []float32{1, 1}},
		down:   {Shape: down.Shape, Data: []float32{1, 3}},
		bias:   {Shape: bias.Shape, Data: []float32{-1, 1}},
	}))(t)
	want := float32(6 / (1 + math.Exp(-2)))
	testcheck.RequireRounded(t, "sigmoid MoE output", results[output].Data, []float32{want}, 1+1, 2*moeFloat64Roundings, 6)
}

func TestExecuteLimitedSigmoidMoE(t *testing.T) {
	builder := tensor.NewBuilder()
	input := builder.Input("input", dtype.F32, tensor.MustShape(1, 1))
	router := builder.Input("router", dtype.F32, tensor.MustShape(1, 1))
	gate := builder.Input("gate", dtype.F32, tensor.MustShape(1, 1, 1))
	up := builder.Input("up", dtype.F32, tensor.MustShape(1, 1, 1))
	down := builder.Input("down", dtype.F32, tensor.MustShape(1, 1, 1))
	output := builder.MoEWithOptions(input, router, up, down, tensor.MoEOptions{Gate: gate, SelectionBias: nil, TopK: 1, NormalizeTopKProb: true, Scale: 1, Routing: tensor.MoERoutingSigmoid, Activation: tensor.MoEActivationSiLU, ExpertIndexDivisor: 1, SwiGLUClamp: 1})
	results := testcheck.Must(Execute([]*tensor.Tensor{output}, map[*tensor.Tensor]Value{
		input:  {Shape: input.Shape, Data: []float32{2}},
		router: {Shape: router.Shape, Data: []float32{0}},
		gate:   {Shape: gate.Shape, Data: []float32{1}},
		up:     {Shape: up.Shape, Data: []float32{2}},
		down:   {Shape: down.Shape, Data: []float32{1}},
	}))(t)
	// The clamp limits the gate's activation to one and the up projection to one: the float64 product of them,
	// the normalized weight one and the down weight one, stored once.
	testcheck.RequireRounded(t, "limited sigmoid MoE output", results[output].Data, []float64{1}, 1, moeFloat64Roundings, 1)
}

func TestExecuteFusedGateUpMoEMatchesSeparate(t *testing.T) {
	builder := tensor.NewBuilder()
	input := builder.Input("input", dtype.F32, tensor.MustShape(1, 1))
	router := builder.Input("router", dtype.F32, tensor.MustShape(1, 2))
	gate := builder.Input("gate", dtype.F32, tensor.MustShape(1, 1, 2))
	up := builder.Input("up", dtype.F32, tensor.MustShape(1, 1, 2))
	gateUp := builder.Input("gate_up", dtype.F32, tensor.MustShape(1, 2, 2))
	down := builder.Input("down", dtype.F32, tensor.MustShape(1, 1, 2))
	separate := builder.MoEWithOptions(input, router, up, down, tensor.MoEOptions{Gate: gate, SelectionBias: nil, TopK: 2, NormalizeTopKProb: true, Scale: 1, Routing: tensor.MoERoutingSigmoid, Activation: tensor.MoEActivationSiLU, ExpertIndexDivisor: 1})
	fused := builder.MoEWithOptions(input, router, gateUp, down, tensor.MoEOptions{SelectionBias: nil, TopK: 2, NormalizeTopKProb: true, Scale: 1, Routing: tensor.MoERoutingSigmoid, Activation: tensor.MoEActivationSiLU, FusedGateUp: true, ExpertIndexDivisor: 1})
	results := testcheck.Must(Execute([]*tensor.Tensor{separate, fused}, map[*tensor.Tensor]Value{
		input:  {Shape: input.Shape, Data: []float32{1}},
		router: {Shape: router.Shape, Data: []float32{2, 1}},
		gate:   {Shape: gate.Shape, Data: []float32{1, 2}},
		up:     {Shape: up.Shape, Data: []float32{3, 4}},
		gateUp: {Shape: gateUp.Shape, Data: []float32{1, 3, 2, 4}},
		down:   {Shape: down.Shape, Data: []float32{1, 3}},
	}))(t)
	// The fused bank only moves where the gate and up rows are read from: the same float64 operations in the
	// same order, stored once, bit for bit.
	if math.Float32bits(results[separate].Data[0]) != math.Float32bits(results[fused].Data[0]) {
		t.Fatalf("fused MoE output = %v, separate = %v", results[fused].Data[0], results[separate].Data[0])
	}
}

func TestExecuteSoftcappedAttention(t *testing.T) {
	builder := tensor.NewBuilder()
	query := builder.Input("query", dtype.F32, tensor.MustShape(1, 1, 1))
	key := builder.Input("key", dtype.F32, tensor.MustShape(1, 1, 2))
	value := builder.Input("value", dtype.F32, tensor.MustShape(1, 1, 2))
	output := builder.AttentionWithOptions(query, key, value, tensor.AttentionOptions{Scale: 1, Softcap: 2, Causal: false, QueryStart: 0})
	testcheck.NoError(t, builder.Err())
	results := testcheck.Must(Execute([]*tensor.Tensor{output}, map[*tensor.Tensor]Value{
		query: {Shape: query.Shape, Data: []float32{1}},
		key:   {Shape: key.Shape, Data: []float32{10, -10}},
		value: {Shape: value.Shape, Data: []float32{1, 3}},
	}))(t)
	capped := 2 * math.Tanh(5)
	want := float32((math.Exp(capped) + 3*math.Exp(-capped)) /
		(math.Exp(capped) + math.Exp(-capped)))
	// Float64 dot, softcap (tanh within an ulp: two roundings, a division and a product), exponentials, sum and
	// weighted sum of two, stored once on each side.
	testcheck.RequireRounded(t, "softcapped attention", results[output].Data, []float32{want}, 1+1, 2*(attentionFloat64Roundings(2)+4), 3)
}

func TestExecuteCachedAttentionAndConcat(t *testing.T) {
	builder := tensor.NewBuilder()
	query := builder.Input("query", dtype.F32, tensor.MustShape(2, 2, 1))
	pastKey := builder.Input("past_key", dtype.F32, tensor.MustShape(2, 1, 2))
	newKey := builder.Input("new_key", dtype.F32, tensor.MustShape(2, 1, 1))
	pastValue := builder.Input("past_value", dtype.F32, tensor.MustShape(2, 1, 2))
	newValue := builder.Input("new_value", dtype.F32, tensor.MustShape(2, 1, 1))
	key := builder.Concat(pastKey, newKey, 2)
	value := builder.Concat(pastValue, newValue, 2)
	output := builder.AttentionWithOptions(query, key, value, tensor.AttentionOptions{Scale: 1, Causal: true, QueryStart: 2})
	testcheck.NoError(t, builder.Err())
	zeroQuery, _ := NewValue(query.Shape, make([]float32, 4))
	zeroPastKey, _ := NewValue(pastKey.Shape, make([]float32, 4))
	zeroNewKey, _ := NewValue(newKey.Shape, make([]float32, 2))
	pastValueData, _ := NewValue(pastValue.Shape, []float32{1, 2, 3, 4})
	newValueData, _ := NewValue(newValue.Shape, []float32{5, 6})
	results := testcheck.Must(Execute([]*tensor.Tensor{key, value, output}, map[*tensor.Tensor]Value{
		query:     zeroQuery,
		pastKey:   zeroPastKey,
		newKey:    zeroNewKey,
		pastValue: pastValueData,
		newValue:  newValueData,
	}))(t)
	if got := results[key].Shape.Dims[2]; got != 3 {
		t.Fatalf("cached key token count = %d, want 3", got)
	}
	want := []float32{3, 4, 3, 4}
	for index := range want {
		if results[output].Data[index] != want[index] {
			t.Fatalf("cached attention[%d] = %v, want %v", index, results[output].Data[index], want[index])
		}
	}
}

func TestExecuteBatchedCachedAttentionAndMiddleConcat(t *testing.T) {
	const (
		width      = 1
		heads      = 1
		pastTokens = 2
		newTokens  = 1
		sequences  = 2
	)
	builder := tensor.NewBuilder()
	query := builder.Input("query", dtype.F32, tensor.MustShape(width, heads, newTokens, sequences))
	pastKey := builder.Input("past_key", dtype.F32, tensor.MustShape(width, heads, pastTokens, sequences))
	newKey := builder.Input("new_key", dtype.F32, tensor.MustShape(width, heads, newTokens, sequences))
	pastValue := builder.Input("past_value", dtype.F32, tensor.MustShape(width, heads, pastTokens, sequences))
	newValue := builder.Input("new_value", dtype.F32, tensor.MustShape(width, heads, newTokens, sequences))
	key := builder.Concat(pastKey, newKey, 2)
	value := builder.Concat(pastValue, newValue, 2)
	output := builder.AttentionWithOptions(query, key, value, tensor.AttentionOptions{Scale: 1, Causal: true, QueryStart: pastTokens})
	testcheck.NoError(t, builder.Err())
	results := testcheck.Must(Execute([]*tensor.Tensor{value, output}, map[*tensor.Tensor]Value{
		query:     {Shape: query.Shape, Data: make([]float32, sequences)},
		pastKey:   {Shape: pastKey.Shape, Data: make([]float32, pastTokens*sequences)},
		newKey:    {Shape: newKey.Shape, Data: make([]float32, newTokens*sequences)},
		pastValue: {Shape: pastValue.Shape, Data: []float32{1, 3, 10, 30}},
		newValue:  {Shape: newValue.Shape, Data: []float32{5, 50}},
	}))(t)
	wantCache := []float32{1, 3, 5, 10, 30, 50}
	if !slices.Equal(results[value].Data, wantCache) {
		t.Fatalf("batched cache = %v, want %v", results[value].Data, wantCache)
	}
	wantOutput := []float32{3, 30}
	if !slices.Equal(results[output].Data, wantOutput) {
		t.Fatalf("batched attention = %v, want %v", results[output].Data, wantOutput)
	}
}

func TestExecuteSymmetricWindowAttention(t *testing.T) {
	builder := tensor.NewBuilder()
	shape := tensor.MustShape(1, 1, 5)
	query := builder.Input("query", dtype.F32, shape)
	key := builder.Input("key", dtype.F32, shape)
	value := builder.Input("value", dtype.F32, shape)
	output := builder.AttentionWithOptions(query, key, value, tensor.AttentionOptions{Scale: 1, SymmetricWindow: true, Window: 4})
	testcheck.NoError(t, builder.Err())
	results := testcheck.Must(Execute([]*tensor.Tensor{output}, map[*tensor.Tensor]Value{
		query: {Shape: shape, Data: []float32{0, 0, 0, 0, 0}},
		key:   {Shape: shape, Data: []float32{0, 0, 0, 0, 0}},
		value: {Shape: shape, Data: []float32{1, 2, 4, 8, 16}},
	}))(t)
	want := []float32{7.0 / 3, 15.0 / 4, 31.0 / 5, 30.0 / 4, 28.0 / 3}
	testcheck.RequireRounded(t, "symmetric attention", results[output].Data, want, 1+1, attentionFloat64Roundings(5), 1+2+4+8+16)
	attributes := output.Attrs.(tensor.AttentionAttributes)
	if !attributes.SymmetricWindow || attributes.Causal || attributes.Window != 4 {
		t.Fatalf("unexpected symmetric attention attributes: %+v", attributes)
	}
}

func TestExecuteSymmetricWindowAttentionWithSinks(t *testing.T) {
	builder := tensor.NewBuilder()
	shape := tensor.MustShape(1, 1, 5)
	query := builder.Input("query", dtype.F32, shape)
	key := builder.Input("key", dtype.F32, shape)
	value := builder.Input("value", dtype.F32, shape)
	sinks := builder.Input("sinks", dtype.F32, tensor.MustShape(1))
	output := builder.AttentionWithOptions(query, key, value, tensor.AttentionOptions{Sinks: sinks, Scale: 1, SymmetricWindow: true, Window: 4})
	results := testcheck.Must(Execute([]*tensor.Tensor{output}, map[*tensor.Tensor]Value{
		query: {Shape: shape, Data: make([]float32, 5)},
		key:   {Shape: shape, Data: make([]float32, 5)},
		value: {Shape: shape, Data: []float32{1, 2, 4, 8, 16}},
		sinks: {Shape: sinks.Shape, Data: []float32{0}},
	}))(t)
	want := []float32{7.0 / 4, 15.0 / 5, 31.0 / 6, 30.0 / 5, 28.0 / 4}
	testcheck.RequireRounded(t, "symmetric sink attention", results[output].Data, want, 1+1, attentionFloat64Roundings(6), 1+2+4+8+16)
}

func TestExecuteChunkedWindowAttention(t *testing.T) {
	builder := tensor.NewBuilder()
	shape := tensor.MustShape(1, 1, 6)
	query := builder.Input("query", dtype.F32, shape)
	key := builder.Input("key", dtype.F32, shape)
	value := builder.Input("value", dtype.F32, shape)
	output := builder.AttentionWithOptions(query, key, value, tensor.AttentionOptions{Scale: 1, Causal: true, ChunkedWindow: true, QueryStart: 0, Window: 4})
	results := testcheck.Must(Execute([]*tensor.Tensor{output}, map[*tensor.Tensor]Value{
		query: {Shape: shape, Data: make([]float32, 6)},
		key:   {Shape: shape, Data: make([]float32, 6)},
		value: {Shape: shape, Data: []float32{1, 2, 4, 8, 16, 32}},
	}))(t)
	want := []float32{1, 1.5, 7.0 / 3, 15.0 / 4, 16, 24}
	testcheck.RequireRounded(t, "chunked attention", results[output].Data, want, 1+1, attentionFloat64Roundings(4), 1+2+4+8+16+32)
	attributes := output.Attrs.(tensor.AttentionAttributes)
	if !attributes.ChunkedWindow || !attributes.Causal || attributes.Window != 4 {
		t.Fatalf("unexpected chunked attention attributes: %+v", attributes)
	}
}

func TestExecuteOpenAIMoEUsesSelectedSoftmaxAndBiases(t *testing.T) {
	builder := tensor.NewBuilder()
	input := builder.Input("input", dtype.F32, tensor.MustShape(2, 1))
	router := builder.Input("router", dtype.F32, tensor.MustShape(2, 2))
	routerBias := builder.Input("router_bias", dtype.F32, tensor.MustShape(2))
	gate := builder.Input("gate", dtype.F32, tensor.MustShape(2, 1, 2))
	gateBias := builder.Input("gate_bias", dtype.F32, tensor.MustShape(1, 2))
	up := builder.Input("up", dtype.F32, tensor.MustShape(2, 1, 2))
	upBias := builder.Input("up_bias", dtype.F32, tensor.MustShape(1, 2))
	down := builder.Input("down", dtype.F32, tensor.MustShape(1, 2, 2))
	downBias := builder.Input("down_bias", dtype.F32, tensor.MustShape(2, 2))
	output := builder.MoEWithOptions(input, router, up, down, tensor.MoEOptions{Gate: gate, Biases: &tensor.MoEBiases{Router: routerBias, Gate: gateBias, Up: upBias, Down: downBias}, TopK: 2, Scale: 1, Routing: tensor.MoERoutingSelectedSoftmax, Activation: tensor.MoEActivationSwiGLUOAI, ExpertIndexDivisor: 1})
	results := testcheck.Must(Execute([]*tensor.Tensor{output}, map[*tensor.Tensor]Value{
		input:      {Shape: input.Shape, Data: []float32{1, 2}},
		router:     {Shape: router.Shape, Data: make([]float32, 4)},
		routerBias: {Shape: routerBias.Shape, Data: []float32{0, float32(math.Log(3))}},
		gate:       {Shape: gate.Shape, Data: make([]float32, 4)},
		gateBias:   {Shape: gateBias.Shape, Data: []float32{1, 2}},
		up:         {Shape: up.Shape, Data: make([]float32, 4)},
		upBias:     {Shape: upBias.Shape, Data: []float32{0, 1}},
		down:       {Shape: down.Shape, Data: []float32{1, 0, 0, 1}},
		downBias:   {Shape: downBias.Shape, Data: []float32{0, 1, 2, 0}},
	}))(t)
	activation0 := 1 / (1 + math.Exp(-1.702))
	activation1 := 2 / (1 + math.Exp(-3.404)) * 2
	want := []float64{0.25*activation0 + 0.75*2, 0.25 + 0.75*activation1}
	// The router bias log 3 stored (one rounding, carried into the weights), the float64 routing, activations and
	// sums, stored once. The largest terms: 0.25 + 0.75*activation1, activation1 below 4.
	testcheck.RequireRounded(t, "OpenAI MoE", results[output].Data, want, 1+1, 2*moeFloat64Roundings, 0.25+0.75*4)
	attributes := output.Attrs.(tensor.MoEAttributes)
	if attributes.Routing != tensor.MoERoutingSelectedSoftmax ||
		attributes.Activation != tensor.MoEActivationSwiGLUOAI ||
		!attributes.HasRouterBias || !attributes.HasExpertBiases {
		t.Fatalf("unexpected OpenAI MoE attributes: %+v", attributes)
	}
}

func TestExecuteDeepSeek4RawAttention(t *testing.T) {
	builder := tensor.NewBuilder()
	query := builder.Input("query", dtype.F32, tensor.MustShape(2, 1, 1))
	cache := builder.Input("cache", dtype.F32, tensor.MustShape(2, 1, 1))
	positions := builder.Input("positions", dtype.F32, tensor.MustShape(1, 1, 1))
	sinks := builder.Input("sinks", dtype.F32, tensor.MustShape(1))
	output := builder.CompressedAttention(query, cache, positions, sinks, nil, nil, nil, nil, nil, nil, nil, nil,
		tensor.CompressedAttentionAttributes{
			Positions: []uint32{0}, Window: 4, Heads: 1, RotaryDimensions: 2,
			FrequencyBase: 10000, FrequencyScale: 1, AttentionFactor: 1, NormEpsilon: 1e-5,
		})
	results := testcheck.Must(Execute([]*tensor.Tensor{output}, map[*tensor.Tensor]Value{
		query:     {Shape: query.Shape, Data: []float32{1, 0}},
		cache:     {Shape: cache.Shape, Data: []float32{3, 4}},
		positions: {Shape: positions.Shape, Data: []float32{0}},
		sinks:     {Shape: sinks.Shape, Data: []float32{-100}},
	}))(t)
	// One key at position zero, its rotation the identity; a sink of -100 moves the weight by exp(-100), far
	// below a rounding. The float64 weight times each value stored (one rounding), added to zero, and rotated back
	// by the identity in float32 (a stored cosine and sine, three roundings).
	testcheck.RequireRounded(t, "DeepSeek 4 raw attention", results[output].Data, []float32{3, 4}, 1+1+3, attentionFloat64Roundings(2), 3+4)
}

func TestExecuteDeepSeek4RawAttentionHonorsPositionGaps(t *testing.T) {
	builder := tensor.NewBuilder()
	query := builder.Input("query", dtype.F32, tensor.MustShape(2, 1, 1))
	sinks := builder.Input("sinks", dtype.F32, tensor.MustShape(1))
	cacheWithGap := builder.Input("cache_with_gap", dtype.F32, tensor.MustShape(2, 1, 3))
	positionsWithGap := builder.Input("positions_with_gap", dtype.F32, tensor.MustShape(1, 1, 3))
	cacheWithoutOld := builder.Input("cache_without_old", dtype.F32, tensor.MustShape(2, 1, 2))
	positionsWithoutOld := builder.Input("positions_without_old", dtype.F32, tensor.MustShape(1, 1, 2))
	attributes := tensor.CompressedAttentionAttributes{
		Positions: []uint32{3}, Window: 3, Heads: 1, RotaryDimensions: 2,
		FrequencyBase: 10000, FrequencyScale: 1, AttentionFactor: 1, NormEpsilon: 1e-5,
	}
	withGap := builder.CompressedAttention(query, cacheWithGap, positionsWithGap, sinks,
		nil, nil, nil, nil, nil, nil, nil, nil, attributes)
	withoutOld := builder.CompressedAttention(query, cacheWithoutOld, positionsWithoutOld, sinks,
		nil, nil, nil, nil, nil, nil, nil, nil, attributes)
	results := testcheck.Must(Execute([]*tensor.Tensor{withGap, withoutOld}, map[*tensor.Tensor]Value{
		query:               {Shape: query.Shape, Data: []float32{0, 0}},
		sinks:               {Shape: sinks.Shape, Data: []float32{-100}},
		cacheWithGap:        {Shape: cacheWithGap.Shape, Data: []float32{100, 25, 2, 1, 4, 3}},
		positionsWithGap:    {Shape: positionsWithGap.Shape, Data: []float32{0, 2, 3}},
		cacheWithoutOld:     {Shape: cacheWithoutOld.Shape, Data: []float32{2, 1, 4, 3}},
		positionsWithoutOld: {Shape: positionsWithoutOld.Shape, Data: []float32{2, 3}},
	}))(t)
	// The same two keys, their rotations and the same float64 softmax on both sides; the float32 accumulation of
	// two weighted values (two roundings) and the inverse rotation (a stored cosine and sine, three) on each side.
	testcheck.RequireRounded(t, "DeepSeek 4 gapped attention", results[withGap].Data, results[withoutOld].Data, 2*(2+1+3), 2*attentionFloat64Roundings(2), 2+1+4+3)
}

func TestDeepSeek4CompressedBlocksSkipIncompletePositionGroup(t *testing.T) {
	shape := tensor.MustShape(2, 1, 4)
	kv := Value{Shape: shape, Data: make([]float32, 8)}
	score := Value{Shape: shape, Data: make([]float32, 8)}
	norm := Value{Shape: tensor.MustShape(1), Data: []float32{1}}
	attributes := tensor.CompressedAttentionAttributes{RotaryDimensions: 0, NormEpsilon: 1e-5}
	blocks := testcheck.Must(compressedAttentionBlocks(kv, score, norm, 4, 1, []uint32{0, 1, 3, 4}, attributes))(t)
	if len(blocks) != 0 {
		t.Fatalf("incomplete DeepSeek 4 compressed blocks = %d", len(blocks))
	}
}

func TestExecuteDeepSeek4CompressedAttention(t *testing.T) {
	for _, test := range []struct {
		name  string
		ratio tensor.CompressionRatio
	}{
		{"overlap", tensor.CompressionOverlap},
		{"wide", tensor.CompressionWide},
	} {
		t.Run(test.name, func(t *testing.T) {
			ratio := test.ratio
			ratioWidth := uint32(ratio)
			builder := tensor.NewBuilder()
			position := ratioWidth - 1
			query := builder.Input("query", dtype.F32, tensor.MustShape(2, 1, 1))
			cache := builder.Input("cache", dtype.F32, tensor.MustShape(2, 1, uint64(ratioWidth)))
			positions := builder.Input("positions", dtype.F32, tensor.MustShape(1, 1, uint64(ratioWidth)))
			sinks := builder.Input("sinks", dtype.F32, tensor.MustShape(1))
			coefficient := ratio.KVWidthMultiplier()
			compressorKV := builder.Input("compressor_kv", dtype.F32, tensor.MustShape(2*coefficient, 1, uint64(ratioWidth)))
			compressorScore := builder.Input("compressor_score", dtype.F32, compressorKV.Shape)
			compressorNorm := builder.Input("compressor_norm", dtype.F32, tensor.MustShape(2))
			var indexerQuery, indexerWeights, indexerKV, indexerScore, indexerNorm *tensor.Tensor
			if ratio.UsesIndexer() {
				indexerQuery = builder.Input("indexer_query", dtype.F32, tensor.MustShape(2, 1, 1))
				indexerWeights = builder.Input("indexer_weights", dtype.F32, tensor.MustShape(1, 1))
				indexerKV = builder.Input("indexer_kv", dtype.F32, tensor.MustShape(4, 1, 4))
				indexerScore = builder.Input("indexer_score", dtype.F32, indexerKV.Shape)
				indexerNorm = builder.Input("indexer_norm", dtype.F32, tensor.MustShape(2))
			}
			output := builder.CompressedAttention(
				query, cache, positions, sinks, compressorKV, compressorScore, compressorNorm,
				indexerQuery, indexerWeights, indexerKV, indexerScore, indexerNorm,
				tensor.CompressedAttentionAttributes{
					Positions: []uint32{position}, Ratio: ratio, Window: 1, Heads: 1,
					IndexerHeads: 1, IndexerTopK: 1, RotaryDimensions: 2,
					FrequencyBase: 10000, FrequencyScale: 1, AttentionFactor: 1, NormEpsilon: 1e-5,
				},
			)
			testcheck.NoError(t, builder.Err())
			cacheData := make([]float32, 2*ratioWidth)
			for token := range ratioWidth {
				cacheData[2*token] = 1
			}
			compressorData := make([]float32, 2*uint32(coefficient)*ratioWidth)
			for token := range ratioWidth {
				compressorData[token*2*uint32(coefficient)+2*(uint32(coefficient)-1)] = 2
			}
			feeds := map[*tensor.Tensor]Value{
				query: {Shape: query.Shape, Data: []float32{0, 0}}, cache: {Shape: cache.Shape, Data: cacheData},
				sinks:           {Shape: sinks.Shape, Data: []float32{-100}},
				compressorKV:    {Shape: compressorKV.Shape, Data: compressorData},
				compressorScore: {Shape: compressorScore.Shape, Data: make([]float32, len(compressorData))},
				compressorNorm:  {Shape: compressorNorm.Shape, Data: []float32{1, 1}},
			}
			positionData := make([]float32, ratioWidth)
			for index := range positionData {
				positionData[index] = float32(index)
			}
			feeds[positions] = Value{Shape: positions.Shape, Data: positionData}
			if ratio.UsesIndexer() {
				feeds[indexerQuery] = Value{Shape: indexerQuery.Shape, Data: []float32{0, 0}}
				feeds[indexerWeights] = Value{Shape: indexerWeights.Shape, Data: []float32{1}}
				feeds[indexerKV] = Value{Shape: indexerKV.Shape, Data: append([]float32(nil), compressorData...)}
				feeds[indexerScore] = Value{Shape: indexerScore.Shape, Data: make([]float32, len(compressorData))}
				feeds[indexerNorm] = Value{Shape: indexerNorm.Shape, Data: []float32{1, 1}}
			}
			results := testcheck.Must(Execute([]*tensor.Tensor{output}, feeds))(t)
			compressed := 2 / math.Sqrt(2+1e-5)
			want := []float64{
				(1 + compressed*math.Cos(float64(position))) / 2,
				-compressed * math.Sin(float64(position)) / 2,
			}
			// The compressed block: its float64 pooling and RMS norm stored (two roundings, epsilon stored: one); its
			// rotation (a stored cosine and sine and three); the weighted values stored and summed over the raw and
			// the compressed key (three); the inverse rotation (four). The want is float64. The largest terms: the
			// two values, one and 2/sqrt(2), their rotation's sum, halved.
			testcheck.RequireRounded(t, "DeepSeek 4 compressed attention", results[output].Data, want, 2+1+4+3+4, 2*attentionFloat64Roundings(2)+2*8, (1+2*math.Sqrt2)/2)
		})
	}
}

func TestExecuteDeepSeek4HCAndFixedRouting(t *testing.T) {
	builder := tensor.NewBuilder()
	input := builder.Input("input", dtype.F32, tensor.MustShape(2, 1))
	hcInput := builder.HyperConnectionInit(input, 2)
	fn := builder.Input("hc_fn", dtype.F32, tensor.MustShape(4, 2))
	scale := builder.Input("hc_scale", dtype.F32, tensor.MustShape(1))
	base := builder.Input("hc_base", dtype.F32, tensor.MustShape(2))
	head := builder.HyperConnectionHead(hcInput, fn, scale, base, 2, 1e-5, 1e-6)
	router := builder.Input("router", dtype.F32, tensor.MustShape(2, 2))
	gate := builder.Input("gate", dtype.F32, tensor.MustShape(2, 1, 2))
	up := builder.Input("up", dtype.F32, tensor.MustShape(2, 1, 2))
	down := builder.Input("down", dtype.F32, tensor.MustShape(1, 2, 2))
	selected := builder.Input("selected", dtype.F32, tensor.MustShape(1, 1))
	moe := builder.MoEWithOptions(input, router, up, down, tensor.MoEOptions{Gate: gate, SelectionBias: nil, SelectedExperts: selected, TopK: 1, NormalizeTopKProb: true, Scale: 1, Routing: tensor.MoERoutingSqrtSoftplus, Activation: tensor.MoEActivationSiLU, ExpertIndexDivisor: 1, SwiGLUClamp: 1})
	results := testcheck.Must(Execute([]*tensor.Tensor{head, moe}, map[*tensor.Tensor]Value{
		input: {Shape: input.Shape, Data: []float32{2, 4}},
		fn:    {Shape: fn.Shape, Data: make([]float32, 8)}, scale: {Shape: scale.Shape, Data: []float32{0}},
		base: {Shape: base.Shape, Data: []float32{0, 0}}, router: {Shape: router.Shape, Data: make([]float32, 4)},
		gate: {Shape: gate.Shape, Data: []float32{0, 0, 2, 0}}, up: {Shape: up.Shape, Data: []float32{0, 0, 1, 0}},
		down: {Shape: down.Shape, Data: []float32{0, 0, 3, 0}}, selected: {Shape: selected.Shape, Data: []float32{1}},
	}))(t)
	// Zero mixes give each stream the float64 weight sigmoid(0) + epsilon (epsilon stored: one rounding): each
	// stream's product stored (one) and the float32 sum of two streams (one); the decimal want stored (one).
	testcheck.RequireRounded(t, "DeepSeek 4 HC head", results[head].Data, []float32{2.000004, 4.000008}, 1+1+1+1, 4, 2*4*(0.5+1e-6))
	wantMoE := float32(3 / (1 + math.Exp(-1)))
	testcheck.RequireRounded(t, "DeepSeek 4 fixed MoE", results[moe].Data[:1], []float32{wantMoE}, 1+1, 2*moeFloat64Roundings, 3)
}

func TestExecuteAttentionWithT5RelativeBias(t *testing.T) {
	builder := tensor.NewBuilder()
	query := builder.Input("query", dtype.F32, tensor.MustShape(1, 1, 2))
	key := builder.Input("key", dtype.F32, tensor.MustShape(1, 1, 2))
	value := builder.Input("value", dtype.F32, tensor.MustShape(1, 1, 2))
	bias := builder.Input("bias", dtype.F32, tensor.MustShape(1, 4))
	output := builder.AttentionWithOptions(query, key, value, tensor.AttentionOptions{Bias: bias, Scale: 1, RelativeBidirectional: true})
	zeroShape := tensor.MustShape(1, 1, 2)
	results := testcheck.Must(Execute([]*tensor.Tensor{output}, map[*tensor.Tensor]Value{
		query: {Shape: zeroShape, Data: []float32{0, 0}},
		key:   {Shape: zeroShape, Data: []float32{0, 0}},
		value: {Shape: zeroShape, Data: []float32{1, 3}},
		bias:  {Shape: tensor.MustShape(1, 4), Data: []float32{0, 0, 0, 10}},
	}))(t)
	// Query 0 sees bias 0 for itself and 10 for the later key: (1 + 3e^10)/(1 + e^10); query 1 sees 0 and 0. The
	// float64 softmax of two stored once.
	far := math.Exp(10)
	testcheck.RequireRounded(t, "relative-bias attention", results[output].Data, []float64{(1 + 3*far) / (1 + far), 2}, 1, attentionFloat64Roundings(2), 3)
}

func TestT5DecoderRelativeBucketUsesAbsoluteQueryPosition(t *testing.T) {
	if got := relativePositionBucket(4, 0, 32, false); got != 4 {
		t.Fatalf("past decoder bucket = %d, want 4", got)
	}
	if got := relativePositionBucket(4, 5, 32, false); got != 0 {
		t.Fatalf("future decoder bucket = %d, want 0", got)
	}
}

func TestExecuteReLU(t *testing.T) {
	builder := tensor.NewBuilder()
	input := builder.Input("input", dtype.F32, tensor.MustShape(4))
	output := builder.ReLU(input)
	results := testcheck.Must(Execute([]*tensor.Tensor{output}, map[*tensor.Tensor]Value{
		input: {Shape: input.Shape, Data: []float32{-2, 0, 1.5, 3}},
	}))(t)
	want := []float32{0, 0, 1.5, 3}
	if !reflect.DeepEqual(results[output].Data, want) {
		t.Fatalf("ReLU = %v, want %v", results[output].Data, want)
	}
}

func TestExecuteSameConv1DAndGroupNorm(t *testing.T) {
	builder := tensor.NewBuilder()
	input := builder.Input("input", dtype.F32, tensor.MustShape(2, 3))
	weight := builder.Input("weight", dtype.F32, tensor.MustShape(3, 2, 1))
	bias := builder.Input("bias", dtype.F32, tensor.MustShape(1, 1))
	convolution := builder.Conv1DSame(input, weight, bias, false)
	normInput := builder.Input("norm_input", dtype.F32, tensor.MustShape(4, 2))
	normWeight := builder.Input("norm_weight", dtype.F32, tensor.MustShape(1, 4))
	normBias := builder.Input("norm_bias", dtype.F32, tensor.MustShape(1, 4))
	normalized := builder.GroupNorm(normInput, normWeight, normBias, 2, 1e-5)
	feeds := map[*tensor.Tensor]Value{
		input:      {Shape: input.Shape, Data: []float32{1, 10, 2, 20, 3, 30}},
		weight:     {Shape: weight.Shape, Data: []float32{1, 1, 1, .1, .1, .1}},
		bias:       {Shape: bias.Shape, Data: []float32{1}},
		normInput:  {Shape: normInput.Shape, Data: []float32{1, 2, 3, 4, 5, 6, 7, 8}},
		normWeight: {Shape: normWeight.Shape, Data: []float32{1, 1, 1, 1}},
		normBias:   {Shape: normBias.Shape, Data: make([]float32, 4)},
	}
	results := testcheck.Must(Execute([]*tensor.Tensor{convolution, normalized}, feeds))(t)
	if !reflect.DeepEqual(results[convolution].Data, []float32{7, 13, 11}) {
		t.Fatalf("same Conv1D = %v, want [7 13 11]", results[convolution].Data)
	}
	// Groups {1,2,5,6} and {3,4,7,8}: mean 3.5 and 5.5, variance 4.25 each.
	inverse := 1 / math.Sqrt(4.25+float64(float32(1e-5)))
	want := []float64{-2.5 * inverse, -1.5 * inverse, -2.5 * inverse, -1.5 * inverse, 1.5 * inverse, 2.5 * inverse, 1.5 * inverse, 2.5 * inverse}
	// The float64 normalization stored (one rounding), the float32 weight product and bias sum (two); the float64
	// mean and variance of four and the root and division on both sides.
	testcheck.RequireRounded(t, "group norm", results[normalized].Data, want, 1+2, 2*(4+4+3), 2.5*inverse)
}

func TestExecuteGroupedMulMat(t *testing.T) {
	builder := tensor.NewBuilder()
	left := builder.Input("left", dtype.F32, tensor.MustShape(2, 2, 2))
	right := builder.Input("right", dtype.F32, tensor.MustShape(2, 2, 2))
	output := builder.GroupedMulMat(left, right)
	results := testcheck.Must(Execute([]*tensor.Tensor{output}, map[*tensor.Tensor]Value{
		left:  {Shape: left.Shape, Data: []float32{1, 2, 3, 4, 5, 6, 7, 8}},
		right: {Shape: right.Shape, Data: []float32{1, 1, 2, 1, 1, 2, 2, 2}},
	}))(t)
	want := []float32{3, 7, 16, 22, 5, 11, 22, 30}
	if !reflect.DeepEqual(results[output].Data, want) {
		t.Fatalf("grouped matmul = %v, want %v", results[output].Data, want)
	}
}

func TestExecuteLoRAProjectionAndEmbedding(t *testing.T) {
	builder := tensor.NewBuilder()
	builder.SetLoRA(map[string][]tensor.LoRADefinition{
		"projection": {{
			AName: "adapter.projection.lora_a", BName: "adapter.projection.lora_b",
			AShape: tensor.MustShape(2, 1), BShape: tensor.MustShape(1, 2),
			AData: []float32{2, 3}, BData: []float32{4, 5}, Scale: 0.5,
		}},
		"token_embd.weight": {{
			AName: "adapter.token.lora_a", BName: "adapter.token.lora_b",
			AShape: tensor.MustShape(1, 3), BShape: tensor.MustShape(1, 2),
			AData: []float32{7, 11, 13}, BData: []float32{2, 3}, Scale: 0.25, Embedding: true,
		}},
	})
	projection := builder.Input("projection", dtype.F32, tensor.MustShape(2, 2))
	input := builder.Input("input", dtype.F32, tensor.MustShape(2, 1))
	table := builder.Input("token_embd.weight", dtype.F32, tensor.MustShape(2, 3))
	projected := builder.MulMat(projection, input)
	embedded := builder.GetRows(table, []uint32{1})
	testcheck.NoError(t, builder.Err())
	results := testcheck.Must(Execute(
		[]*tensor.Tensor{projected, embedded},
		map[*tensor.Tensor]Value{
			projection: {Shape: projection.Shape, Data: []float32{1, 0, 0, 1}},
			input:      {Shape: input.Shape, Data: []float32{1, 2}},
			table:      {Shape: table.Shape, Data: []float32{1, 2, 3, 4, 5, 6}},
		},
	))(t)
	if got, want := results[projected].Data, []float32{17, 22}; !reflect.DeepEqual(got, want) {
		t.Fatalf("projection = %v, want %v", got, want)
	}
	if got, want := results[embedded].Data, []float32{8.5, 12.25}; !reflect.DeepEqual(got, want) {
		t.Fatalf("embedding = %v, want %v", got, want)
	}
}

func TestExecuteGroupedLoRAProjection(t *testing.T) {
	builder := tensor.NewBuilder()
	builder.SetLoRA(map[string][]tensor.LoRADefinition{
		"experts": {{
			AName: "adapter.experts.lora_a", BName: "adapter.experts.lora_b",
			AShape: tensor.MustShape(2, 1, 2), BShape: tensor.MustShape(1, 1, 2),
			AData: []float32{1, 1, 2, 0}, BData: []float32{3, 4}, Scale: 0.5,
		}},
	})
	experts := builder.Input("experts", dtype.F32, tensor.MustShape(2, 1, 2))
	input := builder.Input("input", dtype.F32, tensor.MustShape(2, 2, 1))
	output := builder.GroupedMulMat(experts, input)
	results := testcheck.Must(Execute([]*tensor.Tensor{output}, map[*tensor.Tensor]Value{
		experts: {Shape: experts.Shape, Data: []float32{1, 0, 0, 1}},
		input:   {Shape: input.Shape, Data: []float32{2, 3, 4, 5}},
	}))(t)
	if got, want := results[output].Data, []float32{9.5, 21}; !reflect.DeepEqual(got, want) {
		t.Fatalf("grouped output = %v, want %v", got, want)
	}
}

func TestExecuteLoRAFusedMoE(t *testing.T) {
	builder := tensor.NewBuilder()
	builder.SetLoRA(map[string][]tensor.LoRADefinition{
		"up": {
			{
				AName: "adapter.0.up.lora_a", BName: "adapter.0.up.lora_b",
				AShape: tensor.MustShape(2, 1, 1), BShape: tensor.MustShape(1, 1, 1),
				AData: []float32{1, 1}, BData: []float32{2}, Scale: 1,
			},
			{
				AName: "adapter.1.up.lora_a", BName: "adapter.1.up.lora_b",
				AShape: tensor.MustShape(2, 1, 1), BShape: tensor.MustShape(1, 1, 1),
				AData: []float32{1, 0}, BData: []float32{1}, Scale: 1,
			},
		},
	})
	input := builder.Input("input", dtype.F32, tensor.MustShape(2, 1))
	router := builder.Input("router", dtype.F32, tensor.MustShape(2, 1))
	gate := builder.Input("gate", dtype.F32, tensor.MustShape(2, 1, 1))
	up := builder.Input("up", dtype.F32, tensor.MustShape(2, 1, 1))
	down := builder.Input("down", dtype.F32, tensor.MustShape(1, 2, 1))
	output := builder.MoEWithOptions(input, router, up, down, tensor.MoEOptions{Gate: gate, TopK: 1, NormalizeTopKProb: false, Scale: 1, Routing: tensor.MoERoutingSoftmax, Activation: tensor.MoEActivationSiLU, ExpertIndexDivisor: 1})
	feeds := map[*tensor.Tensor]Value{
		input:  {Shape: input.Shape, Data: []float32{1, 2}},
		router: {Shape: router.Shape, Data: []float32{0, 0}},
		gate:   {Shape: gate.Shape, Data: []float32{1, 0}},
		up:     {Shape: up.Shape, Data: []float32{0, 0}},
		down:   {Shape: down.Shape, Data: []float32{1, 2}},
	}
	results := testcheck.Must(Execute([]*tensor.Tensor{output}, feeds))(t)
	activated := float32(7 / (1 + math.Exp(-1)))
	want := []float32{activated, 2 * activated}
	// The merged weights are whole numbers; the float64 routing and activation stored once; the want stored once
	// and doubled exactly.
	testcheck.RequireRounded(t, "LoRA MoE output", results[output].Data, want, 1+1, 2*moeFloat64Roundings, 2*7)
	merged := false
	for _, node := range testcheck.Must(tensor.CompileProgram(output))(t).Order() {
		merged = merged || node.Op == tensor.OpLoRAMerge
	}
	if !merged {
		t.Fatal("fused MoE omitted LoRA merge")
	}
}

func TestExecuteIndexerScore(t *testing.T) {
	builder := tensor.NewBuilder()
	query := builder.Input("query", dtype.F32, tensor.MustShape(2, 2, 2))
	key := builder.Input("key", dtype.F32, tensor.MustShape(2, 1, 3))
	weights := builder.Input("weights", dtype.F32, tensor.MustShape(2, 2))
	output := builder.IndexerScore(query, key, weights, 0.5, 1)
	results := testcheck.Must(Execute([]*tensor.Tensor{output}, map[*tensor.Tensor]Value{
		query:   {Shape: query.Shape, Data: []float32{1, 0, 0, 1, 1, 1, -1, 1}},
		key:     {Shape: key.Shape, Data: []float32{1, 0, 0, 1, 1, 1}},
		weights: {Shape: weights.Shape, Data: []float32{2, 1, 1, 3}},
	}))(t)
	want := []float32{1, 0.5, float32(math.Inf(-1)), 0.5, 2, 1}
	if !reflect.DeepEqual(results[output].Data, want) {
		t.Fatalf("indexer score = %v, want %v", results[output].Data, want)
	}
}

func TestExecuteWindowPartition2DRoundTrip(t *testing.T) {
	builder := tensor.NewBuilder()
	input := builder.Input("input", dtype.F32, tensor.MustShape(1, 3, 2))
	partitioned := builder.WindowPartition2D(input, 2)
	output := builder.WindowUnpartition2D(partitioned, 3, 2)
	value := Value{Shape: input.Shape, Data: []float32{1, 2, 3, 4, 5, 6}}
	results := testcheck.Must(Execute([]*tensor.Tensor{partitioned, output}, map[*tensor.Tensor]Value{input: value}))(t)
	wantPartition := []float32{1, 2, 4, 5, 3, 0, 6, 0}
	if !reflect.DeepEqual(results[partitioned].Data, wantPartition) {
		t.Fatalf("partition = %v, want %v", results[partitioned].Data, wantPartition)
	}
	if !reflect.DeepEqual(results[output].Data, value.Data) {
		t.Fatalf("round trip = %v, want %v", results[output].Data, value.Data)
	}
}

func TestExecuteSAMAttentionUniform(t *testing.T) {
	builder := tensor.NewBuilder()
	query := builder.Input("query", dtype.F32, tensor.MustShape(1, 1, 4, 2))
	key := builder.Input("key", dtype.F32, tensor.MustShape(1, 1, 4, 2))
	value := builder.Input("value", dtype.F32, tensor.MustShape(1, 1, 4, 2))
	relativeW := builder.Input("relative_w", dtype.F32, tensor.MustShape(1, 3))
	relativeH := builder.Input("relative_h", dtype.F32, tensor.MustShape(1, 3))
	output := builder.SAMAttention(query, key, value, relativeW, relativeH, 1, 1, 2)
	zero := []float32{0, 0, 0, 0, 0, 0, 0, 0}
	results := testcheck.Must(Execute([]*tensor.Tensor{output}, map[*tensor.Tensor]Value{
		query: {Shape: query.Shape, Data: zero}, key: {Shape: key.Shape, Data: zero},
		value:     {Shape: value.Shape, Data: []float32{1, 2, 3, 4, 5, 6, 7, 8}},
		relativeW: {Shape: relativeW.Shape, Data: []float32{0, 0, 0}},
		relativeH: {Shape: relativeH.Shape, Data: []float32{0, 0, 0}},
	}))(t)
	want := []float32{2.5, 2.5, 2.5, 2.5, 6.5, 6.5, 6.5, 6.5}
	if !reflect.DeepEqual(results[output].Data, want) {
		t.Fatalf("SAM attention = %v, want %v", results[output].Data, want)
	}
}

// moeFloat64Roundings counts the float64 roundings on the longest path of the executor's MoE for these one- and
// two-channel fixtures: the router dot and bias (two), the routing function (exponentials within an ulp, a sum and a
// division: four), the normalization (two), the gate and up dots (two), the activation (exponential within an ulp, a
// sum, a division and a product: five), the down product and the routed product and sum (three).
const moeFloat64Roundings = 2 + 4 + 2 + 2 + 5 + 3

// attentionFloat64Roundings counts the float64 roundings on the longest path of the executor's attention over keys
// keys: the score's product and scale (two), the exponential within an ulp (two), the sum of keys, the weighted sum
// of keys (each keys) and the division.
func attentionFloat64Roundings(keys int) int { return 2 + 2 + keys + keys + 1 }

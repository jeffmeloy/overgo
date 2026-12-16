package tabularicl

import (
	"math"
	"slices"
	"testing"

	"overgo/internal/testcheck"
)

func (trainer *Trainer) ParameterCount() int { return trainer.pack.ParameterCount() }

const (
	tabularFixtureRows  = 2
	tabularFixtureCols  = 1
	tabularFixtureTrain = 1
)

var tabularRequestFixture = Request{
	Task: TaskClassification, X: []float32{2, 3}, Y: []float32{1, 0},
	Rows: tabularFixtureRows, Cols: tabularFixtureCols, TrainRows: tabularFixtureTrain,
}

func TestLoadTaskRejectsUnknownHeadBeforeFilesystemAccess(t *testing.T) {
	if _, err := LoadTask(t.TempDir(), "unsupported-fixture-task"); err == nil {
		t.Fatal("unsupported task accepted")
	}
}

func TestValidateRequestRejectsMalformedInputs(t *testing.T) {
	tests := []struct {
		name   string
		mutate func(*Request)
	}{
		{name: "fractional-class", mutate: func(request *Request) { request.Y[0] = 0.5 }},
		{name: "non-finite", mutate: func(request *Request) { request.X[0] = float32(math.NaN()) }},
		{name: "duplicate-categorical-column", mutate: func(request *Request) { request.CatCols = []int{0, 0} }},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			request := tabularRequestFixture
			request.X = append([]float32(nil), request.X...)
			request.Y = append([]float32(nil), request.Y...)
			test.mutate(&request)
			if err := ValidateRequest(request); err == nil {
				t.Fatal("malformed request accepted")
			}
		})
	}
}

// tinyRegressionHead builds a synthetic regression head whose towers carry
// no attention blocks, so the frozen feature program is its embeddings,
// projections and norms alone and the decoder trains over it.
func tinyRegressionHead() *Head {
	const embed, hidden = 2, 3
	seed := uint32(2463534242)
	fill := func(count int) []float32 {
		values := make([]float32, count)
		for index := range values {
			seed ^= seed << 13
			seed ^= seed >> 17
			seed ^= seed << 5
			values[index] = float32(seed%2000)/1000 - 1
		}
		return values
	}
	return &Head{
		Dims: Dims{EmbedDim: embed, NumFreq: 1, FeatureGroupSize: 1, NumCLS: 1, OutDim: 1},
		ff:   fill(1), wNum: fill(2 * embed), bNum: fill(embed),
		cellYL0W: fill(hidden), cellYL0B: fill(hidden), cellYL1W: fill(embed * hidden), cellYL1B: fill(embed),
		iclYL0W: fill(hidden), iclYL0B: fill(hidden), iclYL1W: fill(embed * hidden), iclYL1B: fill(embed),
		col1OutW: fill(embed * embed), col1OutB: fill(embed), col1LN: fill(embed),
		col2OutW: fill(embed * embed), col2OutB: fill(embed), col2LN: fill(embed),
		clsTokens: fill(embed),
		row1:      &encoder{outLN: fill(embed)}, row2: &encoder{outLN: fill(embed)}, icl: &encoder{outLN: fill(embed)},
		decL0W: fill(hidden * embed), decL0B: fill(hidden), decL1W: fill(hidden), decL1B: fill(1),
	}
}

// TestFrozenFeaturesPreserveTrainingAndPrediction compares each decoder
// pass with a fresh encode, including after the decoder changes.
func TestFrozenFeaturesPreserveTrainingAndPrediction(t *testing.T) {
	for _, task := range Tasks() {
		t.Run(task, func(t *testing.T) {
			h := tinyRegressionHead()
			r := Request{Task: task, Rows: 4, Cols: 1, TrainRows: 2,
				X: []float32{1, 2, 3, 4}, Y: []float32{0, 1, 1, 0}}
			if task == TaskClassification {
				h.Dims.IsClassifier, h.Dims.MaxClasses, h.Dims.OutDim = true, 2, 2
				h.cellYLookup = []float32{0, 1, 1, 0}
				h.iclYProjW, h.iclYProjB = h.cellYLookup, []float32{0, 0}
				h.decL1W = append(h.decL1W, 1, 0, -1)
				h.decL1B = append(h.decL1B, 0)
			}
			trainer := &Trainer{head: h, gradients: map[string][]float32{
				decoderInputWeight: make([]float32, len(h.decL0W)), decoderInputBias: make([]float32, len(h.decL0B)),
				decoderOutputWeight: make([]float32, len(h.decL1W)), decoderOutputBias: make([]float32, len(h.decL1B)),
			}}
			table := testcheck.Must(trainer.Prepare(r))(t)
			first := table.Predict()
			evaluate := func(p *PreparedTable) decoderTrainingStep {
				state := decoderTrainingStep{request: p.request, input: p.input}
				testcheck.NoError(t, trainer.forward(&state))
				testcheck.NoError(t, trainer.backward(&state))
				return state
			}
			for range 2 {
				want := testcheck.Must(h.Predict(r.X, r.Y, r.Rows, r.Cols, r.TrainRows, r.CatCols))(t)
				got := evaluate(table)
				fresh := evaluate(testcheck.Must(trainer.Prepare(r))(t))
				if !slices.Equal(table.Predict(), want) || !slices.Equal(got.output, want) || got.result.Loss != fresh.result.Loss {
					t.Fatalf("decoder mismatch with frozen features: %v, want %v", got, fresh)
				}
				h.decL1B[0] -= trainer.gradients[decoderOutputBias][0]
			}
			if slices.Equal(first, table.Predict()) {
				t.Fatal("decoder updates invisible to cached rows")
			}
			r.Y[r.TrainRows]++
			if table.request.Y[r.TrainRows] != 1 {
				t.Fatal("training targets alias the caller")
			}
			if task == TaskClassification {
				r.Y[0] = float32(h.Dims.MaxClasses)
				if _, err := trainer.Prepare(r); err == nil {
					t.Fatal("accepted an out-of-range support class")
				}
			}
		})
	}
}

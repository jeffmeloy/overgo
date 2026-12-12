package sampling

import (
	"math"
	"slices"
	"testing"

	"overgo/internal/testcheck"
)

func TestGreedyAndTieBreak(t *testing.T) {
	sampler := testcheck.Must(New(Config{}))(t)
	id := testcheck.Must(sampler.Sample([]float32{1, 3, 3, 2}))(t)
	if id != 1 {
		t.Fatalf("greedy ID = %d, want 1", id)
	}
}

// TestZeroTemperatureStaysGreedyOffTheRawPath holds Temperature zero to
// argmax when a bias (or grammar) leaves the raw-greedy path and no stage
// order is given: the empty order is the default, whose temperature stage
// keeps the best candidate, never a draw from the whole distribution.
func TestZeroTemperatureStaysGreedyOffTheRawPath(t *testing.T) {
	for seed := range int64(64) {
		sampler := testcheck.Must(New(Config{Seed: seed, LogitBiases: []LogitBias{{Token: 0, Bias: 0}}}))(t)
		id := testcheck.Must(sampler.Sample([]float32{1, 5, 2}))(t)
		if id != 1 {
			t.Fatalf("seed %d chose %d, want the argmax 1", seed, id)
		}
	}
}

func TestIsRawGreedyRejectsLogitTransforms(t *testing.T) {
	greedy := testcheck.Must(New(Config{Temperature: 0}))(t)
	if !greedy.IsRawGreedy() {
		t.Fatal("plain greedy sampler was not recognized")
	}
	for name, config := range map[string]Config{
		"temperature":         {Temperature: 0.5},
		"dynamic temperature": {Temperature: 0, DynatempRange: 0.5},
		"no greedy stage":     {Temperature: 0, Samplers: []SamplerStage{SamplerTopK}},
		"empty chain":         {Temperature: 0, Samplers: []SamplerStage{}},
		"penalty":             {Temperature: 0, RepeatLastN: -1, RepeatPenalty: 1.1},
		"bias":                {Temperature: 0, LogitBiases: []LogitBias{{Token: 1, Bias: 1}}},
		"xtc":                 {Temperature: 0, XTCProbability: 1},
	} {
		t.Run(name, func(t *testing.T) {
			sampler, newErr := New(config)
			if newErr != nil {
				t.Fatal(newErr)
			}
			if sampler.IsRawGreedy() {
				t.Fatal("transforming sampler was recognized as raw greedy")
			}
		})
	}
}

func TestTopKOneIsGreedy(t *testing.T) {
	sampler := testcheck.Must(New(Config{
		Temperature: 1, TopK: 1, TopP: 1, Seed: 7,
		Samplers: []SamplerStage{SamplerTopK, SamplerTopP, SamplerTemperature},
	}))(t)
	for range 20 {
		id, sampleErr := sampler.Sample([]float32{1, 5, 3})
		if sampleErr != nil {
			t.Fatal(sampleErr)
		}
		if id != 1 {
			t.Fatalf("top-k=1 sampled %d, want 1", id)
		}
	}
}

// TestBoundedTopKMatchesFullPipeline: the bounded prefix samples as the full
// pipeline does, for a named order and for the order an omitted one resolves to.
func TestBoundedTopKMatchesFullPipeline(t *testing.T) {
	for name, chain := range map[string]struct {
		order []SamplerStage
		sigma float32
	}{
		"named": {order: defaultSamplerOrder}, "omitted": {},
		// A named chain's idle stages before the cut, as the served defaults name them: top-n-sigma off at -1.
		"named idle": {order: defaultSamplerOrder, sigma: -1},
	} {
		t.Run(name, func(t *testing.T) {
			config := Config{
				Temperature: 0.8, TopK: 3, TopP: 0.9, MinP: 0.05, Seed: 42,
				Samplers: chain.order, RepeatPenalty: 1, TopNSigma: chain.sigma,
			}
			full := testcheck.Must(New(config))(t)
			bounded := testcheck.Must(New(config))(t)
			if limit, ok := bounded.BoundedTopK(); !ok || limit != config.TopK {
				t.Fatalf("bounded top-K = %d, %v", limit, ok)
			}
			logits := []float32{0.2, 1.4, -0.1, 2.1, 0.7}
			ids := []int{3, 1, 4}
			values := []float32{logits[3], logits[1], logits[4]}
			// The sequential stream, then draws keyed by a history's position.
			for index := range 100 {
				var history []int
				if index >= 50 {
					history = make([]int, index)
				}
				want, sampleErr := full.SampleWithHistory(logits, history)
				if sampleErr != nil {
					t.Fatal(sampleErr)
				}
				got, sampleErr := bounded.SampleTopK(ids, values, len(logits), history)
				if sampleErr != nil {
					t.Fatal(sampleErr)
				}
				if got != want {
					t.Fatalf("sample %d = %d, want %d", index, got, want)
				}
			}
		})
	}
}

func TestBoundedTopKRejectsPrefixTransforms(t *testing.T) {
	for name, config := range map[string]Config{
		"penalty": {Temperature: 0.8, TopK: 3, RepeatPenalty: 1.1, RepeatLastN: 64},
		"bias": {
			Temperature: 0.8, TopK: 3,
			LogitBiases: []LogitBias{{Token: 4, Bias: 1}},
		},
		"sigma": {Temperature: 0.8, TopK: 3, TopNSigma: 1},
		"ordered filter": {
			Temperature: 0.8, TopK: 3, TopP: 0.9,
			Samplers: []SamplerStage{SamplerTopP, SamplerTopK, SamplerTemperature},
		},
	} {
		t.Run(name, func(t *testing.T) {
			sampler := testcheck.Must(New(config))(t)
			if limit, ok := sampler.BoundedTopK(); ok || limit != 0 {
				t.Fatalf("unsafe bounded top-K = %d, %v", limit, ok)
			}
		})
	}
}

// TestZeroBiasPreservesOrderedSampling holds temperature zero to the token its chain selects whether a zero logit bias
// takes it off the greedy shortcut or not (SQA-778): typical-p 0.1 before temperature keeps the most typical token of
// [1,0,0,0,0], token 1 of the four tied ones, which the shortcut's argmax had answered as 0; after temperature it
// sees the argmax alone. Tied argmaxes keep the lowest id either way.
func TestZeroBiasPreservesOrderedSampling(t *testing.T) {
	for _, chain := range []struct {
		name   string
		order  []SamplerStage
		logits []float32
		want   int
	}{
		{"typical-p first", defaultSamplerOrder, []float32{1, 0, 0, 0, 0}, 1},
		{"temperature first", []SamplerStage{SamplerTemperature, SamplerTypicalP}, []float32{1, 0, 0, 0, 0}, 0},
		{"typical-p first, tied argmax", defaultSamplerOrder, []float32{1, 1, 0, 0, 0}, 0},
		{"temperature first, tied argmax", []SamplerStage{SamplerTemperature, SamplerTypicalP}, []float32{1, 1, 0, 0, 0}, 0},
	} {
		for _, biases := range [][]LogitBias{nil, {{Token: len(chain.logits) - 1, Bias: 0}}} {
			sampler := testcheck.Must(New(Config{Temperature: 0, TypicalP: 0.1, Samplers: chain.order, LogitBiases: biases}))(t)
			if got := testcheck.Must(sampler.Sample(chain.logits))(t); got != chain.want {
				t.Fatalf("%s over %v with biases %v chose %d, want %d", chain.name, chain.logits, biases, got, chain.want)
			}
		}
	}
}

// TestDisabledFiltersPreserveBoundedSampling holds a named chain's top-p and typical-p at zero or one to no stage
// (SQA-778): they act only inside (0,1), as an omitted chain already read them. Under the default order named, and with
// the filters named before the cut, the bounded draw (SampleTopK) and the full one (SampleWithHistory) choose what the
// chain without the filters chooses at every position until it has drawn each of the cut's tokens; zero had kept the
// top token alone in the full draw. Active filters are the control: they bound the draw where they follow the cut, and
// keep it unbounded where they precede it.
func TestDisabledFiltersPreserveBoundedSampling(t *testing.T) {
	logits := []float32{3, 2.5, 2, 1.5, 1, 0.5, 0, -0.5}
	ids, values := []int{0, 1, 2, 3}, logits[:4]
	base := Config{Temperature: 0.7, TopK: len(ids), Seed: 11}
	reference := testcheck.Must(New(base))(t)
	var draws []int
	for drawn := map[int]bool{}; len(drawn) < len(ids); {
		token := testcheck.Must(reference.SampleWithHistory(logits, make([]int, len(draws)+1)))(t)
		drawn[token] = true
		draws = append(draws, token)
	}
	filtersFirst := []SamplerStage{SamplerTopP, SamplerTypicalP, SamplerTopK, SamplerTemperature}
	for _, filters := range []struct {
		name           string
		topP, typicalP float32
		disabled       bool
	}{
		{"top-p zero", 0, 1, true}, {"typical-p zero", 1, 0, true}, {"both zero", 0, 0, true}, {"both one", 1, 1, true},
		{"top-p active", 0.6, 1, false}, {"typical-p active", 1, 0.6, false},
	} {
		for _, order := range [][]SamplerStage{defaultSamplerOrder, filtersFirst} {
			config := base
			config.TopP, config.TypicalP, config.Samplers = filters.topP, filters.typicalP, order
			full := testcheck.Must(New(config))(t)
			bounded := testcheck.Must(New(config))(t)
			limit, ok := bounded.BoundedTopK()
			if wantBounded := filters.disabled || !slices.Equal(order, filtersFirst); ok != wantBounded || ok && limit != len(ids) {
				t.Fatalf("%s in %v: bounded top-K = %d, %v; want bounded %v", filters.name, order, limit, ok, wantBounded)
			}
			for position, want := range draws {
				history := make([]int, position+1)
				got := testcheck.Must(full.SampleWithHistory(logits, history))(t)
				if filters.disabled && got != want {
					t.Fatalf("%s in %v drew %d at position %d, want the unfiltered chain's %d", filters.name, order, got, position, want)
				}
				if ok {
					if topK := testcheck.Must(bounded.SampleTopK(ids, values, len(logits), history))(t); topK != got {
						t.Fatalf("%s in %v: the bounded draw chose %d at position %d, the full one %d", filters.name, order, topK, position, got)
					}
				}
			}
		}
	}
}

func TestSamplingIsSeedDeterministic(t *testing.T) {
	first, _ := New(Config{Temperature: 0.8, TopK: 3, TopP: 0.9, Seed: 42})
	second, _ := New(Config{Temperature: 0.8, TopK: 3, TopP: 0.9, Seed: 42})
	logits := []float32{1, 2, 3, 4, 5}
	for index := range 100 {
		a := testcheck.Must(first.Sample(logits))(t)
		b := testcheck.Must(second.Sample(logits))(t)
		if a != b {
			t.Fatalf("sample %d differs: %d and %d", index, a, b)
		}
	}
}

func TestExtendedSamplingIsSeedDeterministic(t *testing.T) {
	config := Config{
		Temperature:      0.8,
		TopK:             4,
		TopP:             0.9,
		MinP:             0.05,
		TypicalP:         0.95,
		RepeatLastN:      -1,
		RepeatPenalty:    1.1,
		PresencePenalty:  0.2,
		FrequencyPenalty: 0.1,
		Seed:             42,
	}
	first := testcheck.Must(New(config))(t)
	second := testcheck.Must(New(config))(t)
	logits := []float32{1, 2, 3, 4, 5}
	history := []int{4, 4, 3}
	for index := range 100 {
		a, sampleErr := first.SampleWithHistory(logits, history)
		if sampleErr != nil {
			t.Fatal(sampleErr)
		}
		b, sampleErr := second.SampleWithHistory(logits, history)
		if sampleErr != nil {
			t.Fatal(sampleErr)
		}
		if a != b {
			t.Fatalf("extended sample %d differs: %d and %d", index, a, b)
		}
		history = append(history, a)
	}
}

func TestTopPRestrictsTail(t *testing.T) {
	sampler := testcheck.Must(New(Config{Temperature: 0.1, TopP: 0.5, Seed: 9}))(t)
	for range 20 {
		id, sampleErr := sampler.Sample([]float32{10, 1, 0})
		if sampleErr != nil {
			t.Fatal(sampleErr)
		}
		if id != 0 {
			t.Fatalf("top-p sampled tail ID %d", id)
		}
	}
}

func TestMinPRestrictsRelativeTail(t *testing.T) {
	sampler := testcheck.Must(New(Config{
		Temperature: 1,
		TopP:        1,
		MinP:        0.5,
		Seed:        9,
		Samplers:    []SamplerStage{SamplerMinP, SamplerTemperature},
	}))(t)
	for range 20 {
		id, sampleErr := sampler.Sample([]float32{0, -1, -2})
		if sampleErr != nil {
			t.Fatal(sampleErr)
		}
		if id != 0 {
			t.Fatalf("min-p sampled tail ID %d", id)
		}
	}
}

func TestTypicalPRestrictsAtypicalTail(t *testing.T) {
	sampler := testcheck.Must(New(Config{
		Temperature: 1,
		TopP:        1,
		TypicalP:    0.5,
		Seed:        3,
		Samplers:    []SamplerStage{SamplerTypicalP, SamplerTemperature},
	}))(t)
	for range 20 {
		id, sampleErr := sampler.Sample([]float32{3, 0, 0})
		if sampleErr != nil {
			t.Fatal(sampleErr)
		}
		if id != 0 {
			t.Fatalf("typical-p sampled tail ID %d", id)
		}
	}
}

func TestRepeatPenaltyChangesGreedyChoice(t *testing.T) {
	sampler := testcheck.Must(New(Config{
		RepeatLastN: -1, RepeatPenalty: 2,
		Samplers: []SamplerStage{SamplerPenalties, SamplerTemperature},
	}))(t)
	id := testcheck.Must(sampler.SampleWithHistory([]float32{10, 9}, []int{0}))(t)
	if id != 1 {
		t.Fatalf("penalized greedy ID = %d, want 1", id)
	}
}

func TestPresenceAndFrequencyPenalties(t *testing.T) {
	sampler := testcheck.Must(New(Config{
		RepeatLastN:      -1,
		RepeatPenalty:    1,
		PresencePenalty:  1,
		FrequencyPenalty: 2,
		Samplers:         []SamplerStage{SamplerPenalties, SamplerTemperature},
	}))(t)
	id := testcheck.Must(sampler.SampleWithHistory([]float32{10, 7}, []int{0, 0}))(t)
	if id != 1 {
		t.Fatalf("presence/frequency penalized ID = %d, want 1", id)
	}
}

func TestRepeatWindowUsesOnlySuffix(t *testing.T) {
	sampler := testcheck.Must(New(Config{
		RepeatLastN: 1, RepeatPenalty: 2,
		Samplers: []SamplerStage{SamplerPenalties, SamplerTemperature},
	}))(t)
	id := testcheck.Must(sampler.SampleWithHistory([]float32{10, 9}, []int{0, 1}))(t)
	if id != 0 {
		t.Fatalf("suffix-window greedy ID = %d, want 0", id)
	}
}

func TestSamplerStageOrderChangesCandidateSet(t *testing.T) {
	base := Config{
		RepeatLastN:   -1,
		RepeatPenalty: 10,
		TopK:          1,
	}
	penaltiesFirst := base
	penaltiesFirst.Samplers = []SamplerStage{
		SamplerPenalties,
		SamplerTopK,
		SamplerTemperature,
	}
	topKFirst := base
	topKFirst.Samplers = []SamplerStage{
		SamplerTopK,
		SamplerPenalties,
		SamplerTemperature,
	}
	first := testcheck.Must(New(penaltiesFirst))(t)
	second := testcheck.Must(New(topKFirst))(t)
	logits := []float32{3, 2, 1}
	history := []int{0}
	if id, sampleErr := first.SampleWithHistory(logits, history); sampleErr != nil || id != 1 {
		t.Fatalf("penalties-first ID = %d, %v; want 1", id, sampleErr)
	}
	if id, sampleErr := second.SampleWithHistory(logits, history); sampleErr != nil || id != 0 {
		t.Fatalf("top-k-first ID = %d, %v; want 0", id, sampleErr)
	}
}

func TestParseSamplerOrderAndRejectUnknown(t *testing.T) {
	order := testcheck.Must(ParseSamplerOrder("top_k;penalties;top_k;temperature"))(t)
	want := []SamplerStage{
		SamplerTopK,
		SamplerPenalties,
		SamplerTopK,
		SamplerTemperature,
	}
	if len(order) != len(want) {
		t.Fatalf("order = %v, want %v", order, want)
	}
	for index := range want {
		if order[index] != want[index] {
			t.Fatalf("order = %v, want %v", order, want)
		}
	}
	empty, err := ParseSamplerOrder("none")
	if err != nil || empty == nil || len(empty) != 0 {
		t.Fatalf("empty order = %#v, %v", empty, err)
	}
	// The parsed empty chain runs no stage: with top-k 1 configured, an
	// omitted order keeps the argmax while the empty chain draws from the
	// whole distribution.
	drew, logits := map[int]bool{}, []float32{1, 1.5, 1.2}
	for seed := range int64(64) {
		for _, order := range [][]SamplerStage{nil, empty} {
			sampler, newErr := New(Config{Temperature: 1, TopK: 1, Seed: seed, Samplers: order})
			if newErr != nil {
				t.Fatal(newErr)
			}
			id, sampleErr := sampler.Sample(logits)
			if sampleErr != nil {
				t.Fatal(sampleErr)
			}
			if order == nil && id != 1 {
				t.Fatalf("omitted order with top-k 1 drew %d at seed %d", id, seed)
			}
			if order != nil {
				drew[id] = true
			}
		}
	}
	if len(drew) != len(logits) {
		t.Fatalf("empty chain drew only %v", drew)
	}
	if _, err := ParseSamplerOrder("top_k;tfs_z"); err == nil {
		t.Fatal("unsupported sampler was accepted")
	}
	if _, err := New(Config{Samplers: []SamplerStage{"unknown"}}); err == nil {
		t.Fatal("unknown configured sampler was accepted")
	}
}

func TestTopNSigmaMatchesPinnedUpstreamVectors(t *testing.T) {
	cases := []struct {
		n    float32
		want []float64
	}{
		{n: 1, want: []float64{0, 0, 0.428571, 0.571429}},
		{n: 0, want: []float64{0.1, 0.2, 0.3, 0.4}},
		{n: 3, want: []float64{0.1, 0.2, 0.3, 0.4}},
	}
	for _, test := range cases {
		sampler := testcheck.Must(New(Config{TopNSigma: test.n}))(t)
		candidates := probabilityCandidates([]float64{0.1, 0.2, 0.3, 0.4})
		candidates = testcheck.Must(sampler.applySamplerStage(
			candidates,
			len(candidates),
			nil,
			SamplerTopNSigma,
		))(t)
		got := normalizedCandidateProbabilities(t, candidates, 4)
		for index := range test.want {
			if math.Abs(got[index]-test.want[index]) > 1e-5 {
				t.Fatalf("top-n-sigma %v probabilities = %v, want %v", test.n, got, test.want)
			}
		}
	}
}

func TestXTCMatchesPinnedUpstreamVectors(t *testing.T) {
	cases := []struct {
		threshold float32
		want      []float64
	}{
		{threshold: 0.09, want: []float64{0, 0, 0, 1}},
		{threshold: 0.19, want: []float64{0, 0, 2.0 / 3.0, 1.0 / 3.0}},
		{threshold: 0.29, want: []float64{0, 0.5, 1.0 / 3.0, 1.0 / 6.0}},
		{threshold: 0.39, want: []float64{0.4, 0.3, 0.2, 0.1}},
	}
	for _, test := range cases {
		sampler := testcheck.Must(New(Config{
			XTCProbability: 1,
			XTCThreshold:   test.threshold,
		}))(t)
		candidates := probabilityCandidates([]float64{0.4, 0.3, 0.2, 0.1})
		candidates = testcheck.Must(sampler.applySamplerStage(
			candidates,
			len(candidates),
			nil,
			SamplerXTC,
		))(t)
		got := normalizedCandidateProbabilities(t, candidates, 4)
		for index := range test.want {
			if math.Abs(got[index]-test.want[index]) > 1e-5 {
				t.Fatalf("XTC threshold %v probabilities = %v, want %v", test.threshold, got, test.want)
			}
		}
	}
}

func TestMinKeepRetainsProbabilityFilterFloor(t *testing.T) {
	sampler := testcheck.Must(New(Config{TopP: 0.01, MinP: 0.9, MinKeep: 2}))(t)
	candidates := probabilityCandidates([]float64{0.7, 0.2, 0.09, 0.01})
	for _, stage := range []SamplerStage{SamplerTopP, SamplerMinP} {
		candidates = testcheck.Must(sampler.applySamplerStage(candidates, 4, nil, stage))(t)
		if len(candidates) != 2 {
			t.Fatalf("%s retained %d candidates, want 2", stage, len(candidates))
		}
		candidates = probabilityCandidates([]float64{0.7, 0.2, 0.09, 0.01})
	}
}

func TestDynamicTemperatureMatchesPinnedFormula(t *testing.T) {
	sampler := testcheck.Must(New(Config{
		Temperature:      0.8,
		DynatempRange:    0.4,
		DynatempExponent: 2,
	}))(t)
	candidates := probabilityCandidates([]float64{0.1, 0.2, 0.3, 0.4})
	candidates = testcheck.Must(sampler.applySamplerStage(
		candidates,
		len(candidates),
		nil,
		SamplerTemperature,
	))(t)
	got := normalizedCandidateProbabilities(t, candidates, 4)
	want := []float64{
		0.10798992400900212,
		0.20494320945284927,
		0.2981257733178854,
		0.38894109322026316,
	}
	for index := range want {
		if math.Abs(got[index]-want[index]) > 1e-6 {
			t.Fatalf("dynamic-temperature probabilities = %v, want %v", got, want)
		}
	}
}

func TestZeroDynamicRangeUsesFixedTemperature(t *testing.T) {
	sampler := testcheck.Must(New(Config{
		Temperature:      1,
		DynatempExponent: 2,
	}))(t)
	candidates := probabilityCandidates([]float64{0.1, 0.2, 0.3, 0.4})
	candidates = testcheck.Must(sampler.applySamplerStage(
		candidates,
		len(candidates),
		nil,
		SamplerTemperature,
	))(t)
	got := normalizedCandidateProbabilities(t, candidates, 4)
	want := []float64{0.1, 0.2, 0.3, 0.4}
	for index := range want {
		if math.Abs(got[index]-want[index]) > 1e-6 {
			t.Fatalf("fixed-temperature probabilities = %v, want %v", got, want)
		}
	}
}

func TestAdaptivePFavorsTargetProbability(t *testing.T) {
	const runs = 100
	selectedTarget := 0
	for seed := range runs {
		sampler := testcheck.Must(New(Config{
			AdaptiveTarget: 0.25,
			AdaptiveDecay:  0.9,
			Seed:           int64(seed),
			Samplers:       []SamplerStage{SamplerAdaptiveP},
		}))(t)
		id := testcheck.Must(sampler.Sample([]float32{
			float32(math.Log(0.6)),
			float32(math.Log(0.25)),
			float32(math.Log(0.1)),
			float32(math.Log(0.05)),
		}))(t)
		if id == 1 {
			selectedTarget++
		}
	}
	if selectedTarget < 70 {
		t.Fatalf("adaptive-p selected target-near token %d/%d times", selectedTarget, runs)
	}
}

func TestAdaptivePIsTerminalRegardlessOfListedPosition(t *testing.T) {
	sampler := testcheck.Must(New(Config{
		TopK:           1,
		AdaptiveTarget: 0.25,
		AdaptiveDecay:  0.9,
		Samplers: []SamplerStage{
			SamplerAdaptiveP,
			SamplerTopK,
		},
	}))(t)
	for range 10 {
		id := testcheck.Must(sampler.Sample([]float32{4, 3, 2}))(t)
		if id != 0 {
			t.Fatalf("terminal adaptive-p bypassed later top-k: ID %d", id)
		}
	}
}

func TestLogitBiasAdjustsAndBansTokens(t *testing.T) {
	sampler := testcheck.Must(New(Config{
		LogitBiases: []LogitBias{
			{Token: 1, Bias: 3},
			{Token: 2, Bias: float32(math.Inf(-1))},
		},
	}))(t)
	id := testcheck.Must(sampler.Sample([]float32{2, 0, 100}))(t)
	if id != 1 {
		t.Fatalf("biased greedy ID = %d, want 1", id)
	}
	config := sampler.Config()
	config.LogitBiases[0].Bias = -100
	if sampler.Config().LogitBiases[0].Bias != 3 {
		t.Fatal("sampler logit biases are mutable through Config")
	}
	if _, err := sampler.Sample([]float32{1, 2}); err == nil {
		t.Fatal("out-of-range configured logit bias was accepted")
	}
}

func probabilityCandidates(probabilities []float64) []candidate {
	result := make([]candidate, len(probabilities))
	for index, probability := range probabilities {
		result[index] = candidate{id: index, scaledLogit: math.Log(probability)}
	}
	return result
}

func normalizedCandidateProbabilities(
	t *testing.T,
	candidates []candidate,
	vocabularySize int,
) []float64 {
	t.Helper()
	total := testcheck.Must(candidateProbabilities(candidates))(t)
	result := make([]float64, vocabularySize)
	for _, item := range candidates {
		result[item.id] = item.probability / total
	}
	return result
}

func TestSamplerRejectsInvalidExtendedConfig(t *testing.T) {
	cases := []Config{
		{MinP: 1.1},
		{TypicalP: 1.1},
		{DynatempRange: -1},
		{DynatempRange: float32(math.Inf(1))},
		{DynatempExponent: float32(math.NaN())},
		{AdaptiveTarget: 1.1},
		{AdaptiveTarget: float32(math.Inf(1))},
		{AdaptiveDecay: -0.1},
		{AdaptiveDecay: 1},
		{LogitBiases: []LogitBias{{Token: -1}}},
		{LogitBiases: []LogitBias{{Token: 1, Bias: float32(math.NaN())}}},
		{LogitBiases: []LogitBias{{Token: 1, Bias: float32(math.Inf(1))}}},
		{TopNSigma: float32(math.NaN())},
		{XTCProbability: -1},
		{XTCProbability: 1.1},
		{XTCThreshold: -1},
		{XTCThreshold: 1.1},
		{MinKeep: -1},
		{RepeatLastN: -2},
		{RepeatPenalty: -1},
		{DryMultiplier: -1},
		{DryMultiplier: 1, DryBase: 0.5},
		{DryAllowedLength: -1},
		{DryPenaltyLastN: -2},
		{DryBreakers: [][]int{{}}},
		{DryBreakers: [][]int{{-1}}},
		{Mirostat: 3},
		{Mirostat: 2, MirostatTau: -1},
		{Mirostat: 2, MirostatEta: -1},
	}
	for _, config := range cases {
		if _, err := New(config); err == nil {
			t.Fatalf("New(%+v) succeeded, want error", config)
		}
	}
}

func TestSamplerBlocksSlidingWindowNgram(t *testing.T) {
	base := Config{
		Temperature: 0, NoRepeatNgramSize: 3, NgramWindow: 6,
		Samplers: []SamplerStage{SamplerTemperature},
	}
	sampler := testcheck.Must(New(base))(t)
	logits := []float32{8, 7, 6, 5, 10}
	if token, sampleErr := sampler.SampleWithHistory(logits, []int{1, 2, 3, 4, 2, 3}); sampleErr != nil || token != 0 {
		t.Fatalf("blocked sample = %d, %v; want 0", token, sampleErr)
	}
	base.NgramWindow = 2
	sampler = testcheck.Must(New(base))(t)
	if token, sampleErr := sampler.SampleWithHistory(logits, []int{1, 2, 3, 4, 2, 3}); sampleErr != nil || token != 4 {
		t.Fatalf("windowed sample = %d, %v; want 4", token, sampleErr)
	}
}

func TestSamplerRejectsNegativeNgramPolicy(t *testing.T) {
	if _, err := New(Config{NoRepeatNgramSize: -1}); err == nil {
		t.Fatal("negative no-repeat n-gram size accepted")
	}
	if _, err := New(Config{NgramWindow: -1}); err == nil {
		t.Fatal("negative n-gram window accepted")
	}
}

func TestMirostatV1IsDeterministicAndAdaptive(t *testing.T) {
	config := Config{
		Temperature: 1,
		Mirostat:    1,
		MirostatTau: 3,
		MirostatEta: 0.2,
		Seed:        23,
	}
	first := testcheck.Must(New(config))(t)
	second := testcheck.Must(New(config))(t)
	logits := make([]float32, 64)
	for index := range logits {
		logits[index] = float32(-1.5 * math.Log(float64(index+1)))
	}
	initialMu := first.mu
	for index := range 50 {
		a, sampleErr := first.Sample(logits)
		if sampleErr != nil {
			t.Fatal(sampleErr)
		}
		b, sampleErr := second.Sample(logits)
		if sampleErr != nil {
			t.Fatal(sampleErr)
		}
		if a != b || first.mu != second.mu {
			t.Fatalf("Mirostat v1 step %d differs: IDs %d/%d mu %v/%v", index, a, b, first.mu, second.mu)
		}
	}
	if first.mu == initialMu {
		t.Fatal("Mirostat v1 mu did not adapt")
	}
}

func TestMirostatV2IsDeterministicAndAdaptive(t *testing.T) {
	config := Config{
		Temperature: 1,
		Mirostat:    2,
		MirostatTau: 2,
		MirostatEta: 0.5,
		Seed:        17,
	}
	first := testcheck.Must(New(config))(t)
	second := testcheck.Must(New(config))(t)
	logits := []float32{5, 4, 3, 2}
	initialMu := first.mu
	for index := range 50 {
		a, sampleErr := first.Sample(logits)
		if sampleErr != nil {
			t.Fatal(sampleErr)
		}
		b, sampleErr := second.Sample(logits)
		if sampleErr != nil {
			t.Fatal(sampleErr)
		}
		if a != b || first.mu != second.mu {
			t.Fatalf("Mirostat step %d differs: IDs %d/%d mu %v/%v", index, a, b, first.mu, second.mu)
		}
	}
	if first.mu == initialMu {
		t.Fatal("Mirostat mu did not adapt")
	}
}

func TestMirostatResetRestoresState(t *testing.T) {
	sampler := testcheck.Must(New(Config{
		Temperature: 1,
		Mirostat:    2,
		MirostatTau: 2,
		MirostatEta: 0.5,
		Seed:        9,
	}))(t)
	logits := []float32{3, 2, 1}
	first := testcheck.Must(sampler.Sample(logits))(t)
	sampler.Reset()
	if sampler.mu != 4 {
		t.Fatalf("reset mu = %v, want 4", sampler.mu)
	}
	repeated := testcheck.Must(sampler.Sample(logits))(t)
	if repeated != first {
		t.Fatalf("reset sample = %d, want first sample %d", repeated, first)
	}
}

func TestDRYPenalizesExtendedSequence(t *testing.T) {
	sampler := testcheck.Must(New(Config{
		DryMultiplier:    1,
		DryBase:          2,
		DryAllowedLength: 2,
		DryPenaltyLastN:  -1,
	}))(t)
	id := testcheck.Must(sampler.SampleWithHistory(
		[]float32{10, 9, 0},
		[]int{0, 1, 2, 0, 1, 2},
	))(t)
	if id != 1 {
		t.Fatalf("DRY greedy ID = %d, want 1", id)
	}
}

func TestDRYDisabledLeavesGreedyChoice(t *testing.T) {
	sampler := testcheck.Must(New(Config{}))(t)
	id := testcheck.Must(sampler.SampleWithHistory(
		[]float32{10, 9, 0},
		[]int{0, 1, 2, 0, 1, 2},
	))(t)
	if id != 0 {
		t.Fatalf("disabled DRY greedy ID = %d, want 0", id)
	}
}

func TestDRYSingleTokenBreakerMatchesPinnedUpstreamBehavior(t *testing.T) {
	base := Config{
		DryMultiplier:    2,
		DryBase:          1.1,
		DryAllowedLength: 2,
		DryPenaltyLastN:  6,
		Samplers:         []SamplerStage{SamplerDry, SamplerTemperature},
	}
	withoutBreaker := testcheck.Must(New(base))(t)
	logits := []float32{0, 0, 9, 10, 0}
	history := []int{0, 1, 3, 4, 0, 1}
	id := testcheck.Must(withoutBreaker.SampleWithHistory(logits, history))(t)
	if id != 2 {
		t.Fatalf("DRY without breaker ID = %d, want 2", id)
	}

	base.DryBreakers = [][]int{{3}}
	withBreaker := testcheck.Must(New(base))(t)
	id = testcheck.Must(withBreaker.SampleWithHistory(logits, history))(t)
	if id != 3 {
		t.Fatalf("DRY single-token breaker ID = %d, want 3", id)
	}
}

func TestDRYBreakerConfigurationIsImmutable(t *testing.T) {
	breakers := [][]int{{3, 4}}
	sampler := testcheck.Must(New(Config{DryBreakers: breakers}))(t)
	breakers[0][0] = 9
	config := sampler.Config()
	if config.DryBreakers[0][0] != 3 {
		t.Fatalf("stored breaker changed to %v", config.DryBreakers)
	}
	config.DryBreakers[0][0] = 8
	if sampler.Config().DryBreakers[0][0] != 3 {
		t.Fatal("Config exposed mutable breaker storage")
	}
}

func TestDRYMatchesPinnedUpstreamCoreCase(t *testing.T) {
	sampler := testcheck.Must(New(Config{
		DryMultiplier:    1,
		DryBase:          1.1,
		DryAllowedLength: 2,
		DryPenaltyLastN:  5,
	}))(t)
	logits := []float32{0, 0, 0, 0}
	sampler.applyDry(logits, []int{0, 1, 2, 0, 1})
	want := []float32{0, 0, -1, 0}
	for index := range want {
		if logits[index] != want[index] {
			t.Fatalf("DRY logit[%d] = %v, want %v", index, logits[index], want[index])
		}
	}
}

func TestChoiceGrammarConstrainsGreedyAndSampling(t *testing.T) {
	grammar := testcheck.Must(NewChoiceGrammar(
		[][]int{{2, 4}, {3, 1}},
		[]int{5},
		6,
	))(t)
	sampler := testcheck.Must(New(Config{Temperature: 1, TopP: 1, TopK: 1, Grammar: grammar}))(t)
	logits := []float32{100, 90, 1, 2, 80, 70}
	first := testcheck.Must(sampler.Sample(logits))(t)
	if first != 3 {
		t.Fatalf("grammar first token = %d, want 3", first)
	}
	second := testcheck.Must(sampler.Sample(logits))(t)
	if second != 1 {
		t.Fatalf("grammar second token = %d, want 1", second)
	}
	terminal := testcheck.Must(sampler.Sample(logits))(t)
	if terminal != 5 {
		t.Fatalf("grammar terminal token = %d, want EOS 5", terminal)
	}
}

func TestChoiceGrammarResetAndConfigurationIsolation(t *testing.T) {
	grammar := testcheck.Must(NewChoiceGrammar([][]int{{1, 2}}, []int{3}, 4))(t)
	sampler := testcheck.Must(New(Config{Grammar: grammar}))(t)
	grammar.Transitions[0][1] = -1
	if token, sampleErr := sampler.Sample([]float32{9, 1, 8, 7}); sampleErr != nil || token != 1 {
		t.Fatalf("isolated grammar sample = %d, %v", token, sampleErr)
	}
	sampler.Reset()
	if token, sampleErr := sampler.Sample([]float32{9, 1, 8, 7}); sampleErr != nil || token != 1 {
		t.Fatalf("reset grammar sample = %d, %v", token, sampleErr)
	}
	config := sampler.Config()
	config.Grammar.Transitions[0][1] = -1
	sampler.Reset()
	if token, sampleErr := sampler.Sample([]float32{9, 1, 8, 7}); sampleErr != nil || token != 1 {
		t.Fatalf("configuration exposed grammar state: %d, %v", token, sampleErr)
	}
}

func TestGBNFGrammarConstrainsTokensAndEOS(t *testing.T) {
	grammar := testcheck.Must(newGBNFGrammar(
		`root ::= "a" ("b" | "c")`,
		"root",
		bytePieces("a", "b", "c", "", "x", "ab"),
		[]int{3},
	))(t)
	sampler := testcheck.Must(New(Config{GBNF: grammar}))(t)
	logits := []float32{10, 30, 20, 100, 90, 5}
	first := testcheck.Must(sampler.Sample(logits))(t)
	if first != 0 {
		t.Fatalf("GBNF first token = %d, want 0", first)
	}
	second := testcheck.Must(sampler.Sample(logits))(t)
	if second != 1 {
		t.Fatalf("GBNF second token = %d, want 1", second)
	}
	terminal := testcheck.Must(sampler.Sample(logits))(t)
	if terminal != 3 {
		t.Fatalf("GBNF terminal token = %d, want EOS 3", terminal)
	}

	sampler.Reset()
	logits[5] = 40
	combined := testcheck.Must(sampler.Sample(logits))(t)
	if combined != 5 {
		t.Fatalf("GBNF combined token = %d, want 5", combined)
	}
}

func TestTokenGrammarAndGBNFAreMutuallyExclusive(t *testing.T) {
	tokenGrammar := testcheck.Must(NewChoiceGrammar([][]int{{0}}, []int{1}, 2))(t)
	gbnf := testcheck.Must(newGBNFGrammar(`root ::= "a"`, "root", bytePieces("a", ""), []int{1}))(t)
	if _, err := New(Config{Grammar: tokenGrammar, GBNF: gbnf}); err == nil {
		t.Fatal("sampler accepted token grammar and GBNF together")
	}
}

// TestAFewProbabilitiesAreTheFirstOfAll holds the most probable candidates a
// sampler reports, asked for a few, to those it reports asked for all.
//
// Over a vocabulary where many ids share a logit, so that ids break ties, and
// every seventh id cannot be drawn, the candidates reported for a limit are
// the first so many of those reported for the whole vocabulary, to the bit,
// with the same token drawn at the same probability from the same seed. A few
// are kept in order as the candidates are read once, and many are sorted: the
// limits here stand either side of where the one gives way to the other, and
// the two are one answer. All of them are in order, probability falling and
// id rising among equals, they sum to one, and a candidate of no probability
// is never among them.
func TestAFewProbabilitiesAreTheFirstOfAll(t *testing.T) {
	const vocabulary, undrawable = 4096, 7
	logits := make([]float32, vocabulary)
	drawable := 0
	for id := range logits {
		if id%undrawable == 0 {
			logits[id] = float32(math.Inf(-1))
			continue
		}
		logits[id] = float32((id*7919)%251) / 50
		drawable++
	}
	sample := func(limit int) SampleProbabilityResult {
		t.Helper()
		sampler := testcheck.Must(New(Config{Temperature: 1, Seed: 11}))(t)
		result := testcheck.Must(sampler.SampleWithHistoryProbabilities(slices.Clone(logits), nil, limit))(t)
		return result
	}
	all := sample(vocabulary)
	sum := 0.0
	for index, item := range all.Top {
		sum += item.Probability
		if item.Probability <= 0 || item.ID%undrawable == 0 {
			t.Fatalf("candidate %d of all is %+v, which cannot be drawn", index, item)
		}
		if previous := all.Top[max(index, 1)-1]; index > 0 && (previous.Probability < item.Probability || previous.Probability == item.Probability && previous.ID >= item.ID) {
			t.Fatalf("candidates %d and %d of all, %+v and %+v, are out of order", index-1, index, previous, item)
		}
		if item.ID == all.Token && item.Probability != all.SelectedProbability {
			t.Fatalf("token %d was drawn at %v and is reported at %v", all.Token, all.SelectedProbability, item.Probability)
		}
	}
	if len(all.Top) != drawable || math.Abs(sum-1) > 1e-9 {
		t.Fatalf("all is %d candidates summing to %v, want the %d that can be drawn, summing to one", len(all.Top), sum, drawable)
	}
	for _, limit := range []int{1, 2, 3, 20, 63, 64, 65, 1000} {
		few := sample(limit)
		if few.Token != all.Token || few.SelectedProbability != all.SelectedProbability || !slices.Equal(few.Top, all.Top[:limit]) {
			t.Fatalf("asked for %d: token %d at %v with %v, want token %d at %v with the first %d of all, %v",
				limit, few.Token, few.SelectedProbability, few.Top, all.Token, all.SelectedProbability, limit, all.Top[:limit])
		}
	}
}

func TestPostSamplingProbabilitiesReflectFilteredCandidates(t *testing.T) {
	sampler := testcheck.Must(New(Config{
		Temperature: 1,
		TopK:        2,
		TopP:        1,
		Seed:        7,
		Samplers:    []SamplerStage{SamplerTopK, SamplerTopP, SamplerTemperature},
	}))(t)
	result := testcheck.Must(sampler.SampleWithHistoryProbabilities(
		[]float32{3, 2, 1},
		nil,
		3,
	))(t)
	if len(result.Top) != 2 ||
		result.Top[0].ID != 0 ||
		result.Top[1].ID != 1 ||
		result.Top[0].Probability <= result.Top[1].Probability ||
		math.Abs(
			result.Top[0].Probability+result.Top[1].Probability-1,
		) > 1e-12 {
		t.Fatalf("result = %+v", result)
	}
	foundSelected := false
	for _, item := range result.Top {
		if item.ID == result.Token {
			foundSelected = true
			if item.Probability != result.SelectedProbability {
				t.Fatalf("selected probability = %g, top = %+v", result.SelectedProbability, item)
			}
		}
	}
	if !foundSelected {
		t.Fatalf("selected token %d missing from %+v", result.Token, result.Top)
	}

	greedy := testcheck.Must(New(Config{Temperature: 0}))(t)
	greedyResult := testcheck.Must(greedy.SampleWithHistoryProbabilities(
		[]float32{1, 4, 3},
		nil,
		3,
	))(t)
	if greedyResult.Token != 1 ||
		greedyResult.SelectedProbability != 1 ||
		len(greedyResult.Top) != 1 ||
		greedyResult.Top[0].ID != 1 ||
		greedyResult.Top[0].Probability != 1 {
		t.Fatalf("greedy result = %+v", greedyResult)
	}
}

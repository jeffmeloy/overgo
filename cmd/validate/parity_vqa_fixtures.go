package main

import (
	_ "embed"
	"encoding/json"
	"fmt"
	"math"
	"path/filepath"
	"slices"
	"sync"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/checked"
	"overgo/internal/fixtureasset"
	"overgo/internal/jsonfile"
)

type acceptanceClass string

const (
	acceptNorm         acceptanceClass = "norm"
	acceptProjection   acceptanceClass = "projection"
	acceptAttention    acceptanceClass = "attention"
	acceptPrefill      acceptanceClass = "prefill"
	acceptFirstLayer   acceptanceClass = "layer_first"
	acceptLayer        acceptanceClass = "layer"
	acceptTerminal     acceptanceClass = "terminal"
	acceptDecodeHidden acceptanceClass = "decode_hidden"
	acceptDecodeLogits acceptanceClass = "decode_logits"
	acceptPixelRMS     acceptanceClass = "pixel_rms"
	acceptPixelMaxAbs  acceptanceClass = "pixel_max_abs"
)

var acceptanceClasses = [...]acceptanceClass{
	acceptNorm, acceptProjection, acceptAttention, acceptPrefill, acceptFirstLayer,
	acceptLayer, acceptTerminal, acceptDecodeHidden, acceptDecodeLogits, acceptPixelRMS, acceptPixelMaxAbs,
}

type measurementStage string

const (
	measureTerminal measurementStage = "terminal"
	measureMerger   measurementStage = "merger"
	measureVision   measurementStage = "vision"
	measureDecode   measurementStage = "decode"
)

var measurementStages = [...]measurementStage{measureTerminal, measureMerger, measureVision, measureDecode}

type numericAcceptance struct {
	Absolute float64 `json:"absolute"`
	Relative float64 `json:"relative"`
}

type measurementBudget struct {
	Warmup  int `json:"warmup"`
	Samples int `json:"samples"`
}

type evidencePolicy struct {
	Version     uint16                                 `json:"version"`
	Acceptance  map[acceptanceClass]numericAcceptance  `json:"acceptance"`
	Measurement map[measurementStage]measurementBudget `json:"measurement"`
}

//go:embed parity_vqa_evidence_policy.json
var evidencePolicyJSON []byte

var campaignEvidence = sync.OnceValue(func() evidencePolicy {
	var policy evidencePolicy
	if err := json.Unmarshal(evidencePolicyJSON, &policy); err != nil || policy.Version != artifact.InitialDocumentVersion ||
		len(policy.Acceptance) != len(acceptanceClasses) || len(policy.Measurement) != len(measurementStages) {
		panic("validate -parity vqa: invalid evidence policy")
	}
	for _, class := range acceptanceClasses {
		acceptance := policyEntry(policy.Acceptance, "acceptance", class)
		if !checked.PositiveFinite64(acceptance.Absolute) || !checked.NonNegativeFinite64(acceptance.Relative) {
			panic("validate -parity vqa: invalid acceptance policy")
		}
	}
	for _, stage := range measurementStages {
		budget := policyEntry(policy.Measurement, "measurement", stage)
		if !checked.PositiveInts(budget.Warmup, budget.Samples) {
			panic("validate -parity vqa: invalid measurement policy")
		}
	}
	return policy
})

// policyEntry is the entry of the evidence policy's entries of the kind said that name names; one absent is a policy
// the campaign cannot run under.
func policyEntry[K ~string, V any](entries map[K]V, kind string, name K) V {
	value, ok := entries[name]
	if !ok {
		panic("validate -parity vqa: " + kind + " policy absent: " + string(name))
	}
	return value
}

func acceptance(name acceptanceClass) numericAcceptance {
	return policyEntry(campaignEvidence().Acceptance, "acceptance", name)
}

func measurement(name measurementStage) measurementBudget {
	return policyEntry(campaignEvidence().Measurement, "measurement", name)
}

func measure(budget measurementBudget, run func() error) (time.Duration, error) {
	for range budget.Warmup {
		if err := run(); err != nil {
			return 0, err
		}
	}
	start := time.Now()
	for range budget.Samples {
		if err := run(); err != nil {
			return 0, err
		}
	}
	return time.Since(start) / time.Duration(budget.Samples), nil
}

// Golden fixture schemas (adaptive_new fixtures/rxbrain_vqa_*.json).

type goldenTensor struct {
	Shape      []int     `json:"shape"`
	Sha256     string    `json:"sha256"`
	ProbeIndex []int     `json:"probe_index"`
	ProbeValue []float64 `json:"probe_value"`
	L2         float64   `json:"l2"`
	Mean       float64   `json:"mean"`
}

type processorGolden struct {
	Request struct {
		Images   []string `json:"images"`
		Question string   `json:"question"`
	} `json:"request"`
	InputIDs           []int        `json:"input_ids"`
	ImageGridTHW       []int        `json:"image_grid_thw"`
	ImageMaskPositions []int        `json:"image_mask_positions"`
	NumImageMaskTokens int          `json:"num_image_mask_tokens"`
	PixelValues        goldenTensor `json:"pixel_values"`
	PixelValuesAsset   string       `json:"pixel_values_asset"`
}

type visionGolden struct {
	Block0QKVAsset string                  `json:"block0_qkv_asset"`
	PreBlock0Asset string                  `json:"pre_block0_asset"`
	BlockLastAsset string                  `json:"block_last_asset"`
	ImageGridTHW   []int                   `json:"image_grid_thw"`
	PixelValues    goldenTensor            `json:"pixel_values"`
	VisionTensors  map[string]goldenTensor `json:"vision_tensors"`
}

type prefillGolden struct {
	InputIDs       []int `json:"input_ids"`
	PromptLen      int   `json:"prompt_len"`
	ImageGridTHW   []int `json:"image_grid_thw"`
	PrefillTensors struct {
		LanguageInputsEmbeds    goldenTensor `json:"language_inputs_embeds"`
		ModalityMask            []int        `json:"modality_mask"`
		InputImageMaskPositions []int        `json:"input_image_mask_positions"`
	} `json:"prefill_tensors"`
}

type motGolden struct {
	InputIDs         []int                   `json:"input_ids"`
	PromptLen        int                     `json:"prompt_len"`
	ImageGridTHW     []int                   `json:"image_grid_thw"`
	LayerIndex       int                     `json:"layer_index"`
	LayerOutputAsset string                  `json:"layer_output_asset"`
	MoTTensors       map[string]goldenTensor `json:"mot_tensors"`
}

type logitsGolden struct {
	Shape      []int     `json:"shape"`
	ProbeIndex []int     `json:"probe_index"`
	ProbeValue []float64 `json:"probe_value"`
	TopIndex   []int     `json:"top_index"`
	TopValue   []float64 `json:"top_value"`
}

// indices orders the sparse logits before the ranked ones in a terminal read.
func (g logitsGolden) indices() []int { return slices.Concat(g.ProbeIndex, g.TopIndex) }

// check compares both parts against their own recorded logits.
func (g logitsGolden) check(name string, selected []float32, policy acceptanceClass) error {
	n := len(g.ProbeIndex)
	if len(selected) != n+len(g.TopIndex) {
		return fmt.Errorf("%s: got %d logits for %d sparse and %d ranked positions", name, len(selected), n, len(g.TopIndex))
	}
	if _, err := probeValuesCheck(name+" sparse", selected[:n], g.ProbeValue, policy); err != nil {
		return err
	}
	_, err := probeValuesCheck(name+" top", selected[n:], g.TopValue, policy)
	return err
}

type terminalGolden struct {
	InputIDs        []int                   `json:"input_ids"`
	PromptLen       int                     `json:"prompt_len"`
	ImageGridTHW    []int                   `json:"image_grid_thw"`
	TerminalTensors map[string]goldenTensor `json:"terminal_tensors"`
	LastLogits      logitsGolden            `json:"last_logits"`
}

type decodeStepRecord struct {
	Step        int          `json:"step"`
	Position    int          `json:"position"`
	TokenIn     int          `json:"token_in"`
	NextToken   int          `json:"next_token"`
	FinalHidden goldenTensor `json:"final_hidden"`
	Logits      logitsGolden `json:"logits"`
}

type decodeStepsGolden struct {
	InputIDs        []int              `json:"input_ids"`
	PromptLen       int                `json:"prompt_len"`
	ImageGridTHW    []int              `json:"image_grid_thw"`
	FirstToken      int                `json:"first_token"`
	DecodeStepCount int                `json:"decode_step_count"`
	GeneratedTokens []int              `json:"generated_tokens"`
	DecodeSteps     []decodeStepRecord `json:"decode_steps"`
}

func loadGoldenJSON[T any](fixturesDir, name string) (T, error) {
	var out T
	if err := jsonfile.Decode(filepath.Join(fixturesDir, name), &out); err != nil {
		return out, fmt.Errorf("%s: %w", name, err)
	}
	return out, nil
}

// loadTensorAsset: raw little-endian f32 asset checked against the golden
// sha256 and shape product.
func loadTensorAsset(fixturesDir, asset string, tensor goldenTensor) ([]float32, error) {
	elements, ok := checked.ProductInt(tensor.Shape...)
	if !ok || elements <= 0 {
		return nil, fmt.Errorf("%s has invalid shape %v", asset, tensor.Shape)
	}
	return fixtureasset.LoadF32(fixturesDir, asset, tensor.Sha256, elements)
}

// probeCheck samples the computed tensor in the order of the golden probes.
func probeCheck(name string, values []float32, tensor goldenTensor, policy acceptanceClass) (string, error) {
	if n, ok := checked.ProductInt(tensor.Shape...); !ok || len(tensor.Shape) == 0 || n != len(values) {
		return "", fmt.Errorf("%s: got %d values for golden shape %v", name, len(values), tensor.Shape)
	}
	if len(tensor.ProbeIndex) == 0 || len(tensor.ProbeIndex) != len(tensor.ProbeValue) {
		return "", fmt.Errorf("%s: golden probes %d/%d", name, len(tensor.ProbeIndex), len(tensor.ProbeValue))
	}
	got := make([]float32, len(tensor.ProbeIndex))
	for i, index := range tensor.ProbeIndex {
		if index < 0 || index >= len(values) {
			return "", fmt.Errorf("%s: probe index %d outside [0,%d)", name, index, len(values))
		}
		got[i] = values[index]
	}
	return probeValuesCheck(name, got, tensor.ProbeValue, policy)
}

func probeValuesCheck(name string, got []float32, want []float64, policy acceptanceClass) (string, error) {
	if len(got) == 0 || len(got) != len(want) {
		return "", fmt.Errorf("%s: got %d probes, want %d", name, len(got), len(want))
	}
	contract := acceptance(policy)
	var worst float64
	for i := range got {
		g, w := float64(got[i]), want[i]
		d := math.Abs(g - w)
		limit := contract.Absolute + contract.Relative*math.Abs(w)
		if !checked.Finite64(d) || d > limit {
			return "", fmt.Errorf("%s: probe %d got %.6f vs golden %.6f (|d|=%.4e, limit %.4e)", name, i, g, w, d, limit)
		}
		worst = max(worst, d)
	}
	return fmt.Sprintf("%s worst|d|=%.3e", name, worst), nil
}

func requireIntSliceEqual(name string, got, want []int) error {
	if len(got) != len(want) {
		return fmt.Errorf("%s len %d != %d", name, len(got), len(want))
	}
	for i := range got {
		if got[i] != want[i] {
			return fmt.Errorf("%s[%d] = %d, want %d", name, i, got[i], want[i])
		}
	}
	return nil
}

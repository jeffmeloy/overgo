package model

import (
	"overgo/internal/tensor"
	"overgo/internal/testcheck"
	"strings"
	"testing"
)

// TestNativeArithmeticAdmission holds each native conditioning policy, Transformers' BF16 and ComfyUI's F32
// (moss-encoder-own), to the dense separate-projection gated-delta topology without prediction layers, and to one
// unpadded prompt at static positions, its indices where it has one axis.
func TestNativeArithmeticAdmission(t *testing.T) {
	profile, ok := LookupArchitecture("qwen35")
	if !ok {
		t.Fatal("missing architecture")
	}
	for _, policy := range []ArithmeticPolicy{ArithmeticTransformersBF16, ArithmeticComfyUIF32} {
		for _, fault := range []string{"valid", "unknown", "experts", "prediction", "hyper", "topology"} {
			t.Run(string(policy)+"/"+fault, func(t *testing.T) {
				spec := Spec{CommonSpec: CommonSpec{Arithmetic: policy}}
				candidate := profile
				switch fault {
				case "unknown":
					spec.Arithmetic = "unknown"
				case "experts":
					spec.ExpertCount = 1
				case "prediction":
					spec.NextNPredictLayers = 1
				case "hyper":
					spec.HyperConnectionCount = 1
				case "topology":
					candidate.AttentionGraph.GatedDelta = gatedDeltaInterleavedProjections
				}
				if err := spec.validateArithmetic(candidate); (err == nil) != (fault == "valid") {
					t.Fatal("source arithmetic admission", err)
				}
			})
		}
		for _, fault := range []string{"dynamic", "offset", "empty", "multiple"} {
			t.Run(string(policy)+"/"+fault, func(t *testing.T) {
				b := tensor.NewBuilder()
				context := CachedBlockContext{Builder: b, Positions: []uint32{0}, Sequences: 1}
				switch fault {
				case "dynamic":
					context.CurrentPositions = floatInput(b, "positions", 1)
				case "offset":
					context.Positions[0] = 1
				case "empty":
					context.Positions = nil
				case "multiple":
					context.Sequences = 2
				}
				_, err := executeCompiledLayer(blockDispatchOptions{Context: context, Spec: Spec{CommonSpec: CommonSpec{Arithmetic: policy}}, Plan: &LayerPlan{MultiAxis: true}})
				if err == nil || !strings.Contains(err.Error(), "native conditioning") {
					t.Fatal("unverified execution admitted", err)
				}
			})
		}
	}
}

// The two BF16 normalization orders are not interchangeable. Keep both off
// the ordinary generation profiles, even for closely related checkpoints.
func TestQwen3ConditioningAdmission(t *testing.T) {
	qwen, ok := LookupArchitecture("qwen3")
	if !ok {
		t.Fatal("missing Qwen3")
	}
	gdn, ok := LookupArchitecture("qwen35")
	if !ok {
		t.Fatal("missing Qwen3.5")
	}
	s := Spec{CommonSpec: CommonSpec{Arithmetic: ArithmeticPreScaleBF16}}
	testcheck.NoError(t, s.validateArithmetic(qwen))
	if s.validateArithmetic(gdn) == nil {
		t.Fatal("Qwen3 normalization admitted for gated delta")
	}
	s.NonCausalAttention = true
	if s.validateArithmetic(qwen) == nil {
		t.Fatal("noncausal Qwen3 admitted")
	}
	s.NonCausalAttention = false
	for _, p := range []ArithmeticPolicy{ArithmeticTransformersBF16, ArithmeticComfyUIF32} {
		s.Arithmetic = p
		if s.validateArithmetic(qwen) == nil {
			t.Fatal("gated delta normalization admitted for Qwen3")
		}
	}
}

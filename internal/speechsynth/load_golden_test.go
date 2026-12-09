package speechsynth

import (
	"testing"
)

// TestLoadRefusesContradictoryConfig pins the shape-vs-config cross-check:
// a config that restates a wrong d_model must refuse, not average.
func TestLoadRefusesContradictoryConfig(t *testing.T) {
	shapes := map[string][]int{
		"flow_lm.out_norm.weight":                  {8},
		layerPrefix + "0.norm1.weight":             {8},
		layerPrefix + "0.linear1.weight":           {32, 8},
		layerPrefix + "0.self_attn.in_proj.weight": {24, 8},
		"flow_lm.conditioner.embed.weight":         {11, 8},
		"flow_lm.input_linear.weight":              {8, 4},
		"flow_lm.flow_net.input_proj.weight":       {16, 4},
		resBlockPrefix + "0.in_ln.weight":          {16},
		"flow_lm.flow_net.time_embed.0.freqs":      {4},
	}
	var config artifactConfig
	config.FlowLM.Transformer.NumHeads = 2
	config.FlowLM.Transformer.MaxPeriod = 10000
	if _, err := deriveDims(shapes, config); err != nil {
		t.Fatalf("clean derivation refused: %v", err)
	}
	config.FlowLM.Transformer.DModel = 16 // contradicts derived 8
	if _, err := deriveDims(shapes, config); err == nil {
		t.Fatal("want refusal on contradictory config d_model")
	}
}

package latentimage

import (
	"strings"
	"testing"

	"overgo/internal/cuda/executor"
	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
	"overgo/internal/tensor/reference"
	"overgo/internal/testcheck"
)

func TestFluxDevTextRequiresEOSPerChunk(t *testing.T) {
	clip, t5 := make([]int32, 154), make([]int32, 512)
	clip[77], t5[0] = 49407, 1
	if _, _, err := fluxDevText(t.Context(), "", "", clip, t5); err == nil || !strings.Contains(err.Error(), "T5 chunk lacks EOS") {
		t.Fatalf("missing second T5 EOS: %v", err)
	}
	t5[256] = 1
	if _, _, err := fluxDevText(t.Context(), "", "", clip, t5); err == nil || !strings.Contains(err.Error(), "CLIP chunk lacks EOS") {
		t.Fatalf("missing first CLIP EOS: %v", err)
	}
}

func TestFluxDevTextGraphs(t *testing.T) {
	ids := make([]int32, 77)
	copy(ids, []int32{49406, 123, 49407, 49407})
	clip := testcheck.Must(fluxDevCLIPGraph(ids))(t)
	t5 := testcheck.Must(fluxDevT5Graph())(t)
	if clip.output.Shape != tensor.MustShape(768) || t5.output.Shape != tensor.MustShape(4096, 256) {
		t.Fatalf("unexpected CLIP %v or T5 %v output", clip.output.Shape, t5.output.Shape)
	}
	// The first EOS selects the pooled row even when padding repeats that ID.
	rows := make([]float32, 77*768)
	rows[2*768], rows[3*768] = 9, 17
	pooled := testcheck.Must(reference.ExecuteOperation(clip.output, []reference.Value{{Shape: tensor.MustShape(768, 77), Data: rows}}))(t)
	if pooled.Data[0] != 9 {
		t.Fatalf("CLIP selected %g, want first EOS", pooled.Data[0])
	}
	for _, p := range []*modelEncoderProgram{clip, t5} {
		plan := testcheck.Must(executor.CompileIndexed(p.output))(t)
		count := map[dtype.Type]int{}
		for _, w := range p.weights {
			if _, ok := plan.Graph.InputSlot(w); !ok {
				t.Fatalf("unbound weight %s", w.Name)
			}
			count[w.Type]++
		}
		layers := 0
		for _, node := range testcheck.Must(tensor.Topological(p.output))(t) {
			if node.Op != tensor.OpAttention {
				continue
			}
			layers++
			a := node.Attrs.(tensor.AttentionAttributes)
			if p == clip {
				if !a.Causal || a.Scale != 1.0/8 || len(node.Inputs) != 3 {
					t.Fatalf("CLIP attention %d: %+v", layers, a)
				}
			} else if a.Causal || a.HasKeyBias || !a.RelativeBidirectional || a.RelativeBuckets != 32 || a.Scale != 1 ||
				node.Inputs[3] != p.weights.Node("encoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight") {
				t.Fatalf("T5 attention %d: %+v", layers, a)
			}
		}
		if p == clip && (layers != 12 || count[dtype.F16] != 72 || count[dtype.F32] != 123) ||
			p == t5 && (layers != 24 || count[dtype.F8E4M3] != 168 || count[dtype.F32] != 50) {
			t.Fatalf("%s: %d layers, weights %v", p.input.Name, layers, count)
		}
	}
}

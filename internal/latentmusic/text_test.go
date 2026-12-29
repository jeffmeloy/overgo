package latentmusic

import (
	"testing"

	"overgo/internal/graphruntime"
	"overgo/internal/tensor"
	"overgo/internal/testcheck"
)

// Check a caption whose query projection is wider than the embedding.
// Every checkpoint weight must reach the normalized output.
func TestTextGraph(t *testing.T) {
	dir := t.TempDir()
	testcheck.WriteTextFile(t, dir, "config.json", `{
 "model_type":"qwen3","hidden_size":256,"intermediate_size":768,
 "num_attention_heads":4,"num_key_value_heads":2,"head_dim":128,
 "num_hidden_layers":2,"max_position_embeddings":32,"vocab_size":256,
 "rms_norm_eps":1e-6,"rope_theta":1000000}`)
	m := textModel{plan: testcheck.Must(textPlan(dir))(t)}
	in, out, weights, err := m.graph(7, nil)
	testcheck.NoError(t, err)
	if !out.Shape.Equal(tensor.MustShape(256, 7)) {
		t.Fatal("unexpected caption shape", out.Shape)
	}
	p := testcheck.Must(graphruntime.CompileResidentProgram("caption", []*tensor.Tensor{in}, []*tensor.Tensor{out}))(t)
	for _, w := range weights {
		if _, ok := p.Graph.InputSlot(w); !ok {
			t.Fatal("unused weight", w.Name)
		}
	}
}

package hfgguf

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"io"
	"math"
	"math/big"
	"strings"
	"testing"

	"overgo/internal/model"
	"overgo/internal/safetensors"
	"overgo/internal/testcheck"
)

// TestConditionalHiddenOutputRequiresNativeTextWeights checks the BF16 load of a mixed-storage conditional tower.
func TestConditionalHiddenOutputRequiresNativeTextWeights(t *testing.T) {
	t.Parallel()
	const prefix = "model.language_model."
	const decay = prefix + "layers.0.linear_attn.A_log"
	const group = prefix + "layers.0.linear_attn.norm.weight"
	const norm = prefix + "norm.weight"
	repo := qwen35Fixture(t)
	repo.Identity.Architectures = []string{"Qwen3_5ForConditionalGeneration"}
	text := testcheck.Must(qwen35TextConfig(repo.Config))(t)
	text["dtype"] = json.RawMessage(`"bfloat16"`)
	repo.Config["text_config"] = testcheck.Must(json.Marshal(text))(t)
	put := func(name, storage string, value float32) {
		t.Helper()
		w := repo.Tensors.Tensors[name]
		b := binary.LittleEndian.AppendUint32(nil, math.Float32bits(value))
		if storage == "BF16" {
			b = b[2:]
		}
		b = bytes.Repeat(b, int(w.Elements()))
		repo.Tensors.Tensors[name] = testcheck.Must(safetensors.NewTensor(name, storage, w.Shape, bytes.NewReader(b), 0, int64(len(b))))(t)
	}
	put(decay, "F32", 0.123456)
	put(group, "F32", 0.987654)
	put(norm, "BF16", 0.5)
	c := testcheck.Must(InspectLanguageModel(repo, LanguageHidden))(t)
	if c.Spec.Arithmetic != model.ArithmeticTransformersBF16 || c.Weights.Output != nil || c.Spec.NextNPredictLayers != 0 {
		t.Fatalf("conditional hidden output has arithmetic %q or prediction layers", c.Spec.Arithmetic)
	}
	// ComfyUI-PlatoKeys 0749065b calls AutoModel.from_pretrained(dtype=bfloat16).
	// Transformers 5.14.1 loads the F32 scales and log decays as BF16.
	// Use the checkpoint values and an independent eight-bit significand
	// to check the cast before the first recurrent layer.
	expected := map[string]float32{decay: 0.123456, group: 0.987654, norm: 1.5}
	for _, binding := range c.Bindings() {
		if !strings.HasPrefix(binding.Source, prefix) {
			t.Fatal("non-language weight in hidden catalog", binding.Source)
		}
		if want, ok := expected[binding.Source]; ok {
			want, _ = new(big.Float).SetPrec(8).SetMode(big.ToNearestEven).SetFloat64(float64(want)).Float32()
			payload := testcheck.Must(c.Payload(binding.Target))(t)
			data := testcheck.Must(io.ReadAll(payload.Data))(t)
			if got := math.Float32frombits(binary.LittleEndian.Uint32(data)); got != want {
				t.Fatalf("%s = %v, want %v", binding.Source, got, want)
			}
			delete(expected, binding.Source)
		}
	}
	if len(expected) != 0 {
		t.Fatal("missing bindings", expected)
	}
	token := testcheck.Must(InspectLanguageModel(repo, LanguageTokens))(t)
	if token.Spec.Arithmetic != "" || token.Spec.NextNPredictLayers == 0 {
		t.Fatal("hidden-state selection changed prediction")
	}
	if _, err := InspectLanguageModel(repo, LanguageHiddenComfyUI); err == nil {
		t.Fatal("granted ComfyUI base arithmetic to a conditional checkpoint")
	}
	repo.Config["dtype"] = json.RawMessage(`"float32"`)
	if _, err := InspectLanguageModel(repo, LanguageHidden); err == nil {
		t.Fatal("conflicting declarations")
	}
	delete(repo.Config, "dtype")
	put(norm, "F32", 0.5)
	if _, err := InspectLanguageModel(repo, LanguageHidden); err == nil {
		t.Fatal("unrelated mixed storage")
	}
}

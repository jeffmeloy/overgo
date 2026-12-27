package inference

import (
	"testing"

	"overgo/internal/gguf"
	"overgo/internal/gguftest"
	"overgo/internal/model"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
	"overgo/internal/tokenizer"
)

func TestSelectedModelTensorsIncludesGenericNextN(t *testing.T) {
	info := func(name string) gguf.TensorInfo { return gguf.TensorInfo{Name: name} }
	outputNorm := info("blk.1.nextn.shared_head_norm.weight")
	layerOutputNorm := info("blk.1.layer_output_norm.weight")
	mtp := model.AppendedDraftWeights{
		Layer: model.LayerWeights{
			AttentionNorm: new(info("blk.1.attn_norm.weight")),
			AttentionQKV:  new(info("blk.1.attn_qkv.weight")),
		},
		EHProjection:    info("blk.1.nextn.eh_proj.weight"),
		EmbeddingNorm:   info("blk.1.nextn.enorm.weight"),
		HiddenNorm:      info("blk.1.nextn.hnorm.weight"),
		LayerOutputNorm: &layerOutputNorm,
		OutputNorm:      &outputNorm,
	}
	weights := model.Weights{TokenEmbedding: info("token_embd.weight"), AppendedSingleDraft: []model.AppendedDraftWeights{mtp}}
	file := &gguf.File{Tensors: []gguf.TensorInfo{
		weights.TokenEmbedding, *mtp.Layer.AttentionNorm, *mtp.Layer.AttentionQKV,
		mtp.EHProjection, mtp.EmbeddingNorm, mtp.HiddenNorm, layerOutputNorm, outputNorm,
	}}
	selected := selectedModelTensors(file, weights)
	names := make(map[string]bool, len(selected))
	for _, item := range selected {
		names[item.Name] = true
	}
	for _, item := range file.Tensors {
		if !names[item.Name] {
			t.Fatalf("NextN tensor %q was not selected", item.Name)
		}
	}
}

func appendedDraftFixture(t *testing.T) *Runner {
	t.Helper()
	var tensors []gguf.TensorData
	add := func(name string, shape ...uint64) {
		tensors = append(tensors, testutil.GGUFTensorF32(name+".weight", shape, len(tensors)+1))
	}
	add("token_embd", 8, 8)
	add("output_norm", 8)
	add("output", 8, 8)
	for _, p := range []string{"blk.0.", "blk.1."} {
		add(p+"attn_norm", 8)
		add(p+"attn_qkv", 8, 16)
		add(p+"attn_output", 8, 8)
		add(p+"post_attention_norm", 8)
		add(p+"ffn_norm", 8)
		add(p+"ffn_up", 8, 24)
		add(p+"ffn_down", 12, 8)
		add(p+"post_ffw_norm", 8)
	}
	add("blk.1.nextn.eh_proj", 16, 8)
	add("blk.1.nextn.enorm", 8)
	add("blk.1.nextn.hnorm", 8)
	add("blk.1.nextn.shared_head_norm", 8)
	file := testcheck.Must(gguf.Open(gguftest.TempGGUF(t, "appended.gguf", nil, tensors)))(t)
	t.Cleanup(func() { testcheck.NoError(t, file.Close()) })
	spec := bindFixtureSpec(model.Spec{
		CommonSpec: model.CommonSpec{Architecture: "glm4", BlockCount: 1, NextNPredictLayers: 1,
			EmbeddingLength: 8, FeedForwardLength: 12, VocabularySize: 8, RMSNormEpsilon: 1e-5, ContextLength: 16},
		AttentionSpec: model.AttentionSpec{HeadCount: 2, HeadCountKV: 1, KeyLength: 4, ValueLength: 4,
			RopeDimensionCount: 4, RopeFrequencyBase: 10000},
	})
	runner := fixtureRunner(spec, testcheck.Must(model.ReadWeights(file, spec))(t))
	runner.file, runner.vocab = file, &tokenizer.Vocab{Tokens: make([]tokenizer.Token, spec.VocabularySize)}
	return runner
}

func TestValidateGLM4NextNAvailability(t *testing.T) {
	runner := appendedDraftFixture(t)
	if _, _, ok := runner.lookupSingleHeadMTP(); !ok {
		t.Fatal("missing GLM4 NextN catalog")
	}
	runner.weights.AppendedSingleDraft = nil
	if _, _, ok := runner.lookupSingleHeadMTP(); ok {
		t.Fatal("GLM4 without loaded NextN block was accepted")
	}
}

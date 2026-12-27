package inference

import (
	"testing"

	"overgo/internal/gguf"
	"overgo/internal/model"
	"overgo/internal/tokenizer"
)

func TestModelPropertiesReturnsDetachedGGUFMetadata(t *testing.T) {
	runner := &Runner{preparedModel: preparedModel{path: "model.gguf",
		file: &gguf.File{
			Metadata: []gguf.Metadata{{
				Key: "general.file_type",
				Value: gguf.Value{
					Type: gguf.ValueTypeUint32,
					Data: uint32(30),
				},
			},
				{
					Key: "tokenizer.chat_template",
					Value: gguf.Value{
						Type: gguf.ValueTypeString,
						Data: "{{ messages }}",
					},
				}},
			Tensors: []gguf.TensorInfo{
				{Dimensions: 2, Shape: [gguf.MaxDimensions]uint64{2, 3}, Size: 12},
				{Dimensions: 1, Shape: [gguf.MaxDimensions]uint64{4}, Size: 8},
			},
		},
		spec: model.Spec{CommonSpec: model.CommonSpec{Name: "fixture",
			Architecture:      "qwen3",
			ContextLength:     32768,
			EmbeddingLength:   2560,
			FeedForwardLength: 9728,
			BlockCount:        36,

			VocabularySize: 3}, AttentionSpec: model.AttentionSpec{HeadCount: 32,
			HeadCountKV: 8},
		},
		vocab: &tokenizer.Vocab{
			Model: "gpt2",
			Tokens: []tokenizer.Token{
				{Text: "normal"},
				{Text: "<bos>"},
				{Text: "<eos>"},
			},
			BOS: 1,
			EOS: 2,
		}},
	}

	properties := runner.ModelProperties()
	if properties.Path != "model.gguf" ||
		properties.Name != "fixture" ||
		properties.Architecture != "qwen3" ||
		properties.FileType != "IQ4_XS - 4.25 bpw" ||
		properties.ContextLength != 32768 ||
		properties.VocabularySize != 3 ||
		properties.VocabularyType != "gpt2" ||
		properties.ParameterCount != 10 ||
		properties.ModelSize != 20 ||
		properties.ChatTemplate != "{{ messages }}" ||
		properties.BOSToken != "<bos>" ||
		properties.EOSToken != "<eos>" {
		t.Fatalf("properties = %+v", properties)
	}
}

func TestModelPropertiesHandlesUnavailableOptionalMetadata(t *testing.T) {
	runner := &Runner{preparedModel: preparedModel{file: &gguf.File{},
		spec: model.Spec{CommonSpec: model.CommonSpec{VocabularySize: 0}},
		vocab: &tokenizer.Vocab{
			Tokens: []tokenizer.Token{{Text: "x"}},
			BOS:    tokenizer.NullToken,
			EOS:    tokenizer.NullToken,
		}},
	}
	properties := runner.ModelProperties()
	if properties.FileType != "" ||
		properties.ChatTemplate != "" ||
		properties.BOSToken != "" ||
		properties.EOSToken != "" ||
		properties.VocabularySize != 1 {
		t.Fatalf("properties = %+v", properties)
	}
}

func TestModelPropertyCountsRejectOverflow(t *testing.T) {
	file := &gguf.File{Tensors: []gguf.TensorInfo{{
		Dimensions: 1,
		Shape:      [gguf.MaxDimensions]uint64{^uint64(0)},
		Size:       ^uint64(0),
	}, {
		Dimensions: 1,
		Shape:      [gguf.MaxDimensions]uint64{1},
		Size:       1,
	}}}
	for _, test := range []struct{ shape, size, parameters, bytes uint64 }{
		{^uint64(0), ^uint64(0), 0, 0},
		{^uint64(0), 2, 0, 3},
		{2, ^uint64(0), 3, 0},
	} {
		file.Tensors[0].Shape[0], file.Tensors[0].Size = test.shape, test.size
		got := (&Runner{preparedModel: preparedModel{file: file}}).ModelProperties()
		if got.ParameterCount != test.parameters || got.ModelSize != test.bytes {
			t.Fatalf("counts for %+v = %d, %d", test, got.ParameterCount, got.ModelSize)
		}
	}
	// A tensor whose own element count overflows is one gguf's reader refuses, so a read model never holds one.
	defer func() {
		if recover() == nil {
			t.Fatal("a tensor without an element count was counted")
		}
	}()
	file.Tensors[0] = gguf.TensorInfo{Dimensions: 2, Shape: [gguf.MaxDimensions]uint64{^uint64(0), 2}}
	(&Runner{preparedModel: preparedModel{file: file}}).ModelProperties()
}

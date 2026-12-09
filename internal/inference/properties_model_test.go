//go:build modeltest

package inference

import (
	"testing"

	"overgo/internal/gguf"
	"overgo/internal/model"
	"overgo/internal/modeltest"
	"overgo/internal/testcheck"
	"overgo/internal/tokenizer"
)

// TestModelPropertiesFromRealGGUF holds the properties of the smallest registered Qwen2 GGUF to its metadata. The file
// type is not held: the GGUFs overgo converts declare none (finding evidence:sha256:8deb002ede8a0b41).
func TestModelPropertiesFromRealGGUF(t *testing.T) {
	path := modeltest.GGUF(t, "qwen2")
	file := testcheck.Must(gguf.Open(path))(t)
	defer file.Close()
	spec := testcheck.Must(model.ReadSpec(file))(t)
	vocab := testcheck.Must(tokenizer.Load(file))(t)
	runner := &Runner{preparedModel: preparedModel{path: path,
		file:  file,
		spec:  spec,
		vocab: vocab},
	}
	properties := runner.ModelProperties()
	if properties.Path != path ||
		properties.Name == "" ||
		properties.Architecture != "qwen2" ||
		properties.ContextLength == 0 ||
		properties.EmbeddingLength == 0 ||
		properties.BlockCount == 0 ||
		properties.VocabularySize != uint32(vocab.Len()) ||
		properties.EOSToken == "" {
		t.Fatalf("properties = %+v", properties)
	}
	if properties.VocabularyType == "" ||
		properties.ParameterCount == 0 ||
		properties.ModelSize == 0 {
		t.Fatalf("incomplete model counts = %+v", properties)
	}
}

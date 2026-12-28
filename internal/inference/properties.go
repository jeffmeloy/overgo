package inference

import (
	"fmt"

	"overgo/internal/checked"
	"overgo/internal/model"
	"overgo/internal/modelapi"
	"overgo/internal/tokenizer"
)

// ModelProperties: returns detached snapshot of loaded model's public
// metadata; safe to call without entering generation mutex
func (r *Runner) ModelProperties() modelapi.ModelProperties {
	if r == nil {
		return modelapi.ModelProperties{}
	}
	r.propertiesOnce.Do(func() { r.properties = r.readProperties() })
	return r.properties
}

func (r *Runner) readProperties() modelapi.ModelProperties {
	properties := modelapi.ModelProperties{
		Path:              r.path,
		Name:              r.spec.Name,
		Architecture:      r.spec.Architecture,
		FileType:          model.MetadataFileType(r.file),
		ContextLength:     r.spec.ContextLength,
		EmbeddingLength:   r.spec.EmbeddingLength,
		FeedForwardLength: r.spec.FeedForwardLength,
		BlockCount:        r.spec.BlockCount,
		HeadCount:         r.spec.HeadCount,
		HeadCountKV:       r.spec.HeadCountKV,
		VocabularySize:    r.spec.VocabularySize,
		ChatTemplate:      r.chatTemplateSource(nil),
	}
	properties.ChatTools = modelapi.SupportsChatTools(r.toolTemplate(properties.ChatTemplate))
	if r.file != nil {
		parametersOK, bytesOK := true, true
		for _, tensor := range r.file.Tensors {
			count, err := tensor.ElementCount()
			if err != nil {
				// The GGUF reader refuses tensors without a valid element count.
				panic(fmt.Errorf("inference: a read model's tensor has no element count: %w", err))
			}
			if parametersOK {
				properties.ParameterCount, parametersOK = checked.Add64(properties.ParameterCount, count)
			}
			if bytesOK {
				properties.ModelSize, bytesOK = checked.Add64(properties.ModelSize, tensor.Size)
			}
		}
	}
	if r.vocab != nil {
		properties.VocabularyType = r.vocab.Model
		properties.BOSToken = vocabularyTokenText(r.vocab, r.vocab.BOS)
		properties.EOSToken = vocabularyTokenText(r.vocab, r.vocab.EOS)
		if properties.VocabularySize == 0 {
			properties.VocabularySize = uint32(r.vocab.Len())
		}
	}
	return properties
}

func vocabularyTokenText(vocab *tokenizer.Vocab, id tokenizer.TokenID) string {
	token, ok := vocab.Token(id)
	if !ok {
		return ""
	}
	return token.Text
}

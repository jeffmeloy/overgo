package inference

import (
	"overgo/internal/modelapi"
	"overgo/internal/tokenizer"
)

// NewChatOutputStream: loaded-template stream parser.
func (r *Runner) NewChatOutputStream(
	tools []modelapi.ChatTool,
) (modelapi.ChatOutputStream, error) {
	if r == nil {
		return nil, errRunnerNil
	}
	return modelapi.NewChatOutputStream(r.chatTemplateSource(tools), tools), nil
}

// NewChatOutputStreamForPrompt uses the actual prepared token sequence when
// supplied, including a projected-media prompt that differs from its text.
func (r *Runner) NewChatOutputStreamForPrompt(prompt string, ids []tokenizer.TokenID, tools []modelapi.ChatTool) (modelapi.ChatOutputStream, error) {
	if r == nil {
		return nil, errRunnerNil
	}
	if ids != nil {
		var err error
		prompt, err = r.Detokenize(ids, modelapi.RenderPrompt)
		if err != nil {
			return nil, err
		}
	}
	return modelapi.NewChatOutputStreamForVocabulary(r.chatTemplateSource(tools), prompt, tools, r.vocab)
}

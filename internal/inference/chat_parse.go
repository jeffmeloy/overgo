package inference

import (
	"cmp"

	"overgo/internal/model"
	"overgo/internal/modelapi"
)

// ParseChatOutput separates reasoning, visible content, and tool calls using
// syntax advertised by loaded GGUF chat template
func (r *Runner) ParseChatOutput(
	output string,
	tools []modelapi.ChatTool,
) (modelapi.ChatMessage, error) {
	if r == nil {
		return modelapi.ChatMessage{}, errRunnerNil
	}
	return modelapi.ParseChatOutput(r.chatTemplateSource(tools), output, tools)
}

func (r *Runner) chatTemplateSource(tools []modelapi.ChatTool) string {
	source := model.MetadataString(r.file, "tokenizer.chat_template")
	if len(tools) != 0 {
		return r.toolTemplate(source)
	}
	return source
}

func (r *Runner) toolTemplate(fallback string) string {
	return cmp.Or(model.MetadataString(r.file, "tokenizer.chat_template.tool_use"), fallback)
}

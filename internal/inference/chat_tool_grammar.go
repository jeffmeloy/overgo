package inference

import (
	"overgo/internal/modelapi"
)

// ChatToolGrammar: returns lazy GBNF grammar that activates when model
// begins tool-call delimiter advertised by its GGUF template
func (r *Runner) ChatToolGrammar(
	tools []modelapi.ChatTool,
	required bool,
	enableThinking bool,
	parallelToolCalls bool,
) (source, root string, triggerPatterns []string, err error) {
	if r == nil {
		return "", "", nil, errRunnerNil
	}
	return modelapi.ChatToolGrammar(r.chatTemplateSource(tools), tools, required, enableThinking, parallelToolCalls)
}

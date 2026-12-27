package inference

import (
	"errors"
	"fmt"
	"strings"
	"time"

	"overgo/internal/jinja"
	"overgo/internal/modelapi"
)

// NewChatJinjaEnvAt builds the template environment with the two functions
// transformers gives a chat template beside Jinja2's own: strftime_now and
// raise_exception. tojson, which transformers also defines its own way, is
// the engine's.
func NewChatJinjaEnvAt(at time.Time) *jinja.Env {
	env := jinja.New()
	env.SetLimits(jinja.ChatLimits())
	strftime := newChatTemplateStrftime(at)
	env.SetGlobal("strftime_now", func(args []any, _ map[string]any) (any, error) {
		format := ""
		if len(args) >= 1 {
			if s, ok := args[0].(string); ok {
				format = s
			}
		}
		return strftime(format)
	})
	env.SetGlobal("raise_exception", func(args []any, _ map[string]any) (any, error) {
		message := ""
		if len(args) >= 1 {
			if s, ok := args[0].(string); ok {
				message = s
			}
		}
		_, err := chatTemplateRaiseException(message)
		return nil, err
	})
	return env
}

// formatJinjaChatNative renders the chat template with overgo's own engine
// (internal/jinja).
func (r *Runner) formatJinjaChatNative(
	source string,
	messages []modelapi.ChatMessage,
	options modelapi.ChatFormatOptions,
) (string, error) {
	if len(messages) == 0 {
		return "", errors.New("inference: chat message list is empty")
	}
	context, err := r.buildChatContext(messages, options)
	if err != nil {
		return "", err
	}
	env := NewChatJinjaEnvAt(time.Now())
	result, err := env.Render(source, context)
	if err != nil {
		return "", fmt.Errorf("inference: execute GGUF chat template: %w", err)
	}
	bos := context["bos_token"].(string)
	if r.vocab.AddBOS && bos != "" {
		result = strings.TrimPrefix(result, bos)
	}
	if result == "" {
		return "", errors.New("inference: chat template produced an empty prompt")
	}
	return result, nil
}

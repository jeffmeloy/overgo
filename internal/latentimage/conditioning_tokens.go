package latentimage

import (
	"errors"
	"os"
	"path/filepath"
	"strings"

	"overgo/internal/hfbpe"
)

// ConditioningTokenizer applies the native prompting policy with the specified
// encoder's tokenizer. Each side renders its own template and reads back the
// bytes of its own tokens before any pair is admitted for capture.
func (p Profile) ConditioningTokenizer(directory string) (func(string) (string, []int, []int, error), error) {
	if err := p.validateIdentity(); err != nil {
		return nil, err
	}
	tok, err := hfbpe.Load(directory)
	if err != nil {
		return nil, err
	}
	template, err := os.ReadFile(filepath.Join(directory, "chat_template.jinja"))
	if err != nil {
		return nil, err
	}
	policy := p.Prompt
	policy.ChatTemplate = string(template)
	if policy.ChatTemplate == "" || p.Rotary == nil {
		return nil, errors.New("latent image: missing rotary chat template")
	}
	return func(prompt string) (string, []int, []int, error) {
		input, err := renderTextInput(tok, prompt, policy)
		if err != nil {
			return "", nil, nil, err
		}
		if input.Truncated || input.Weights != nil || input.PromptRows != len(input.IDs) {
			return "", nil, nil, errors.New("latent image: capture requires complete unweighted prompt rows")
		}
		pieces, err := tok.TokenBytes(input.IDs)
		if err != nil {
			return "", nil, nil, err
		}
		var text strings.Builder
		ends := make([]int, len(pieces))
		for i, piece := range pieces {
			text.Write(piece)
			ends[i] = text.Len()
		}
		return text.String(), input.IDs, ends, nil
	}, nil
}

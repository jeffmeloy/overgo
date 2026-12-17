package latentimage

import (
	"errors"
	"os"
	"path/filepath"
	"strings"

	"overgo/internal/hfbpe"
	"overgo/internal/hfgguf"
	"overgo/internal/hfrepo"
	"overgo/internal/tensor"
)

// ConditioningTokenizer applies the native prompting policy with the specified
// encoder's tokenizer. Each side renders its own template and reads back the
// bytes of its own tokens before any pair is admitted for capture.
func (p Profile) ConditioningTokenizer(directory, encoder string, width uint64) (func(string) (string, []int, []int, error), error) {
	if err := p.validateIdentity(); err != nil {
		return nil, err
	}
	source, err := hfrepo.Open(encoder)
	if err != nil {
		return nil, err
	}
	catalog, err := hfgguf.InspectLanguageModel(source, hfgguf.LanguageHidden)
	if err = errors.Join(err, source.Close()); err != nil {
		return nil, err
	}
	if uint64(catalog.Spec.EmbeddingLength) != width {
		return nil, errors.New("latent image: conditioning width differs from admission")
	}
	plan, err := planModelEncoder(catalog)
	if err != nil {
		return nil, err
	}
	checked := map[int]bool{}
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
		// Build the same per-block graph as encodeEach, once per actual length.
		// The graph uses only tensor metadata and includes the final normalization.
		if rows := len(input.IDs); !checked[rows] {
			for block := range plan.LayerCount() {
				program, err := compileModelEncoderFrom(plan, catalog, rows, block, block+1)
				if err != nil {
					return "", nil, nil, err
				}
				if !program.output.Shape.Equal(tensor.MustShape(width, uint64(rows))) {
					return "", nil, nil, errors.New("latent image: conditioning graph changed row geometry")
				}
			}
			checked[rows] = true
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

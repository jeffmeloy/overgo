package latentimage

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"time"

	"overgo/internal/checked"
	"overgo/internal/dataroot/readnotes"
	"overgo/internal/graphruntime"
	"overgo/internal/hfbpe"
	"overgo/internal/hfgguf"
	"overgo/internal/hfrepo"
	"overgo/internal/tensor"
)

// ConditioningEncoder keeps one catalog and the exact unpadded requests it rendered.
type ConditioningEncoder struct {
	model   modelConditioner
	checked map[int]bool
	inputs  []textInput
}

// OpenConditioningEncoder checks the admitted text tower before any device load.
func (p Profile) OpenConditioningEncoder(directory, encoder string, width uint64) (_ *ConditioningEncoder, err error) {
	if err := p.validateIdentity(); err != nil {
		return nil, err
	}
	source, err := hfrepo.Open(encoder)
	if err != nil {
		return nil, err
	}
	defer func() {
		if err != nil {
			err = errors.Join(err, source.Close())
		}
	}()
	catalog, err := hfgguf.InspectLanguageModel(source, hfgguf.LanguageHidden)
	if err != nil {
		return nil, err
	}
	if uint64(catalog.Spec.EmbeddingLength) != width {
		return nil, errors.New("latent image: conditioning width differs from admission")
	}
	tok, err := hfbpe.Load(directory)
	if err != nil {
		return nil, err
	}
	template, err := os.ReadFile(readnotes.Path(filepath.Join(directory, "chat_template.jinja")))
	if err != nil {
		return nil, err
	}
	policy := p.Prompt
	policy.ChatTemplate = string(template)
	if policy.ChatTemplate == "" || p.Rotary == nil {
		return nil, errors.New("latent image: missing rotary chat template")
	}
	return &ConditioningEncoder{model: modelConditioner{source: source, catalog: catalog, root: encoder, tokenizer: tok, template: policy}, checked: map[int]bool{}}, nil
}

// Close releases the source of the encoder's weights.
func (c *ConditioningEncoder) Close() error { return c.model.close() }

// NextBatch preserves the current inputs for replay until the next panel
// starts tokenizing. Both batches use the same catalog and graph checks.
func (c *ConditioningEncoder) NextBatch() func(string) (string, []int, []int, error) {
	first := true
	return func(prompt string) (string, []int, []int, error) {
		if first {
			c.inputs = nil
			first = false
		}
		return c.Tokenize(prompt)
	}
}

// Tokenize renders one prompt and checks each block at its actual length once.
func (c *ConditioningEncoder) Tokenize(prompt string) (string, []int, []int, error) {
	m := &c.model
	input, err := renderTextInput(m.tokenizer, prompt, m.template)
	if err != nil {
		return "", nil, nil, err
	}
	if input.Truncated || input.Weights != nil || input.PromptRows != len(input.IDs) {
		return "", nil, nil, errors.New("latent image: capture requires complete unweighted prompt rows")
	}
	if err := unpadded(input); err != nil {
		return "", nil, nil, err
	}
	if rows := len(input.IDs); !c.checked[rows] {
		spec := m.catalog.Spec
		for block := range int(spec.BlockCount) {
			program, err := m.program(rows, block, block+1, nil)
			if err != nil {
				return "", nil, nil, err
			}
			if !program.output.Shape.Equal(tensor.MustShape(uint64(spec.EmbeddingLength), uint64(rows))) {
				return "", nil, nil, errors.New("latent image: conditioning graph changed row geometry")
			}
		}
		c.checked[rows] = true
	}
	pieces, err := m.tokenizer.TokenBytes(input.IDs)
	if err != nil {
		return "", nil, nil, err
	}
	var text strings.Builder
	ends := make([]int, len(pieces))
	for i, piece := range pieces {
		text.Write(piece)
		ends[i] = text.Len()
	}
	c.inputs = append(c.inputs, input)
	return text.String(), input.IDs, ends, nil
}

// Capture runs one block at a time over every checked sequence, including the negative control.
// The device charge spans placement through readback and release, excluding the wait for the card.
func (c *ConditioningEncoder) Capture(ctx context.Context, sequences [][]int) (rows [][]float32, peak uint64, charge time.Duration, err error) {
	if len(sequences) == 0 || len(sequences) != len(c.inputs) {
		return nil, 0, 0, errors.New("latent image: incomplete capture batch")
	}
	embeddings := make([][]float32, len(sequences))
	for i, input := range c.inputs {
		if !slices.Equal(input.IDs, sequences[i]) {
			return nil, 0, 0, errors.New("latent image: capture token sequence changed")
		}
		embeddings[i], err = c.model.embedding(input)
		if err != nil {
			return nil, 0, 0, err
		}
	}
	session, err := graphruntime.NewResidentSession(tensor.FirstOffset)
	if err != nil {
		return nil, 0, 0, err
	}
	start := time.Now()
	tapped, err := c.model.encodeEach(ctx, session, c.inputs, embeddings, []int{int(c.model.catalog.Spec.BlockCount) - 1})
	for _, taps := range tapped {
		rows = append(rows, taps[0])
	}
	stats, readErr := session.Stats()
	err = errors.Join(err, readErr, session.Close())
	return rows, stats.Device.PeakBytes, time.Since(start), err
}

// CheckRows verifies a replayed matrix against the exact native input already tokenized.
// The projection sees every row in order, including the template and empty prompt.
func (c *ConditioningEncoder) CheckRows(index int, ids []int, hidden []float32) error {
	if index < 0 || index >= len(c.inputs) {
		return errors.New("latent image: unknown conditioning sequence")
	}
	return c.inputs[index].checkRows(ids, hidden, int(c.model.catalog.Spec.EmbeddingLength))
}

func (text textInput) checkRows(ids []int, hidden []float32, width int) error {
	n, ok := checked.ProductInt(len(ids), width)
	if !ok || width <= 0 || len(hidden) != n || text.Truncated || text.Weights != nil || text.PromptRows != len(ids) || !slices.Equal(ids, text.IDs) {
		return errors.New("latent image: conditioning differs from the projection input")
	}
	if err := unpadded(text); err != nil {
		return err
	}
	for _, v := range hidden {
		if !checked.Finite32(v) {
			return errors.New("latent image: nonfinite conditioning")
		}
	}
	return nil
}

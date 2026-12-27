package main

import (
	"flag"
	"fmt"

	"overgo/internal/controlvector"
)

// controlVectorCommand validates a portable map for a model. A plain copy
// preserves additive magnitudes. Removing a protected direction explicitly
// requests a unit vector in the remaining span at each included layer.
func controlVectorCommand(flags *flag.FlagSet, args []string) error {
	input := flags.String("input", "", "control vector GGUF")
	model := flags.String("model", "", "expected model hint")
	layers := flags.Int("layers", 0, "model layer count")
	width := flags.Int("width", 0, "residual width")
	output := flags.String("output", "", "new portable GGUF file (default: validate only)")
	protect := flags.String("protect", "", "remove this map's directions and normalize each result (requires -output)")
	if err := flags.Parse(args); err != nil {
		return err
	}
	if flags.NArg() != 0 || *input == "" || *model == "" || *layers < 1 || *width < 1 || *protect != "" && *output == "" {
		return fmt.Errorf("usage: %s -input map.gguf -model hint -layers n -width n [-output new.gguf [-protect keep.gguf]]", flags.Name())
	}
	m, err := controlvector.Load(*input, *model, *layers, *width)
	if err != nil {
		return fmt.Errorf("input: %w", err)
	}
	if *protect != "" {
		keep, err := controlvector.Load(*protect, *model, *layers, *width)
		if err != nil {
			return fmt.Errorf("protected map: %w", err)
		}
		for layer, row := range m.Directions {
			other, ok := keep.Directions[layer]
			if !ok {
				return fmt.Errorf("protected map is missing layer %d", layer)
			}
			direction, err := controlvector.Basis(m.Width, row, other)
			if err != nil {
				return fmt.Errorf("layer %d: %w", layer, err)
			}
			m.Directions[layer] = direction
		}
	}
	if *output != "" {
		if err := m.Save(*output); err != nil {
			return fmt.Errorf("output: %w", err)
		}
	}
	fmt.Printf("model %s, %d of %d layers, width %d, mode %s\n", m.Model, len(m.Directions), m.Layers, m.Width, m.Mode)
	return nil
}

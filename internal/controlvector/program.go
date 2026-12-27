package controlvector

import (
	"crypto/sha256"
	"errors"
	"fmt"
	"math"

	"overgo/internal/binaryschema"
	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
	"overgo/internal/tensor/reference"
)

// Config selects an inclusive one-based range. Map order fixes the signs and
// orientation of coefficients before positive-only clipping.
type Config struct {
	Maps        []Map
	Mode        string
	Strength    float32
	First, Last int
}

// Program is an immutable, runner-local binding. A nil program is the stock graph.
type Program struct {
	model        string
	depth, width int
	signature    [sha256.Size]byte
	layers       map[int]projection
	mode         string
	strength     float32
}

type projection struct {
	rows, columns reference.Value
}

// Compile checks the whole selection before opening a session. The program
// retains its own values so later mutations cannot invalidate cached results.
func Compile(c Config, model string, layers, width int) (*Program, error) {
	if c.Strength == 0 && len(c.Maps) == 0 {
		return nil, nil
	}
	if len(c.Maps) == 0 || c.First < 1 || c.Last < c.First || c.Last > layers || math.IsNaN(float64(c.Strength)) || math.IsInf(float64(c.Strength), 0) {
		return nil, errors.New("invalid residual control range, strength or map count")
	}
	switch c.Mode {
	case "add":
		if len(c.Maps) != 1 {
			return nil, errors.New("addition takes one control map")
		}
	case "project", "project-pos":
		if len(c.Maps) > width {
			return nil, errors.New("too many directions for the model width")
		}
	default:
		return nil, errors.New("invalid residual control mode")
	}
	for _, m := range c.Maps {
		if err := m.validate(); err != nil {
			return nil, err
		}
		if m.Model != model || m.Width != width || m.Layers != layers {
			return nil, errors.New("residual control does not match the model")
		}
		for layer := c.First; layer <= c.Last; layer++ {
			if _, ok := m.Directions[layer]; !ok {
				return nil, fmt.Errorf("no direction for selected layer %d", layer)
			}
		}
	}
	// A zero setting on a selected map still has to identify a valid control.
	if c.Strength == 0 {
		return nil, nil
	}
	h := sha256.New()
	for _, v := range []int{len(model), len(c.Mode), layers, width, len(c.Maps), c.First, c.Last, int(math.Float32bits(c.Strength))} {
		binaryschema.HashUint64(h, uint64(v))
	}
	_, _ = h.Write([]byte(model))
	_, _ = h.Write([]byte(c.Mode))
	p := &Program{model: model, depth: layers, width: width, mode: c.Mode, strength: c.Strength, layers: make(map[int]projection)}
	for layer := c.First; layer <= c.Last; layer++ {
		var rows []float32
		for _, m := range c.Maps {
			rows = append(rows, m.Directions[layer]...)
		}
		_, _ = h.Write(binaryschema.LittleEndian.Float32s(rows))
		var pair projection
		rank := len(c.Maps)
		if c.Mode == "add" {
			for _, v := range rows {
				if math.IsInf(float64(v*c.Strength), 0) {
					return nil, errors.New("scaled residual direction overflows")
				}
			}
		} else {
			basis, err := Basis(width, rows, nil)
			if err != nil {
				return nil, fmt.Errorf("layer %d: %w", layer, err)
			}
			rows = basis
			columns := rows
			if rank > 1 {
				columns = make([]float32, len(rows))
				for i, v := range rows {
					columns[(i%width)*rank+i/width] = v
				}
			}
			pair.columns = reference.Value{Shape: tensor.MustShape(uint64(rank), uint64(width)), Data: columns}
		}
		pair.rows = reference.Value{Shape: tensor.MustShape(uint64(width), uint64(rank)), Data: rows}
		p.layers[layer] = pair
	}
	copy(p.signature[:], h.Sum(nil))
	return p, nil
}

// Fits checks a precompiled request against the actual runner, even when
// it came from a different caller than the server's recipe resolver.
func (p *Program) Fits(model string, layers, width int) bool {
	return p != nil && p.model == model && p.depth == layers && p.width == width && len(p.layers) != 0
}

// Signature identifies every applied coefficient and its interpretation.
func (p *Program) Signature() [sha256.Size]byte {
	if p == nil {
		return [sha256.Size]byte{}
	}
	return p.signature
}

// Apply follows one residual block with the same exact-compute graph on host
// and device. Inputs are bound once when a device decode session is built.
func (p *Program) Apply(b *tensor.Builder, feeds map[*tensor.Tensor]reference.Value, prefix string, layer int, x *tensor.Tensor) *tensor.Tensor {
	if p == nil {
		return x
	}
	pair, ok := p.layers[layer]
	if !ok {
		return x
	}
	name := fmt.Sprintf("%scontrol.%d", prefix, layer)
	bind := func(suffix string, value reference.Value) *tensor.Tensor {
		node := b.Input(name+suffix, dtype.F32, value.Shape)
		feeds[node] = value
		return node
	}
	rows := bind(".rows", pair.rows)
	if p.mode == "add" {
		return b.Add(x, b.Scale(rows, p.strength))
	}
	coeff := b.MulMatWithCompute(rows, x, tensor.MulMatComputeExact)
	if p.mode == "project-pos" {
		coeff = b.ReLU(coeff)
	}
	delta := b.MulMatWithCompute(bind(".columns", pair.columns), coeff, tensor.MulMatComputeExact)
	return b.Add(x, b.Scale(delta, -p.strength))
}

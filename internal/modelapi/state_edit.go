package modelapi

import (
	"crypto/sha256"
	"errors"
	"fmt"
	"math"

	"overgo/internal/artifact"
	"overgo/internal/binaryschema"
	"overgo/internal/tensor"
)

// StateEdit is a prepared request input. Its slices are private so the
// prompt identity and the edit cannot diverge after preparation.
type StateEdit struct {
	target           artifact.ID
	signature        [sha256.Size]byte
	factor, epsilon  float32
	layers           map[int]stateWeights
	shape, gainShape tensor.Shape
}

type stateWeights struct{ bias, gain []float32 }

// StateEditConfig holds the arithmetic and schedule of a released LPTune edit.
type StateEditConfig struct {
	Operator, Schedule       string
	Scale, Strength, Epsilon float32
	Scaled                   bool
	Layers                   []uint32
}

// PrepareStateEdit translates B[layer, grouped head, key, value] and
// G[layer, grouped head, key, 1] to the target's key-contiguous layout.
// grouped maps each runtime head to the adapter's head.
func PrepareStateEdit(target artifact.ID, c StateEditConfig, width uint32, grouped []uint32, bias, gain []float32) (*StateEdit, error) {
	if !target.Valid() || c.Operator != "latentport.lptune.v1" || c.Schedule != "once_before_consuming_first_generated_token" || c.Scaled {
		return nil, errors.New("unsupported recurrent state edit target, operator or schedule")
	}
	factor := c.Scale * c.Strength
	if !(c.Epsilon > 0 && c.Epsilon <= math.MaxFloat32 && c.Scale > 0 && c.Scale <= math.MaxFloat32 && math.Abs(float64(factor)) <= math.MaxFloat32) {
		return nil, errors.New("invalid recurrent edit scale, strength or epsilon")
	}
	if width == 0 || len(grouped) == 0 || len(c.Layers) == 0 ||
		len(gain)%int(width) != 0 || len(gain)/int(width) != len(c.Layers)*len(grouped) || len(bias)%int(width) != 0 || len(bias)/int(width) != len(gain) {
		return nil, errors.New("recurrent edit dimensions differ")
	}
	for i := 1; i < len(c.Layers); i++ {
		if c.Layers[i] <= c.Layers[i-1] {
			return nil, errors.New("recurrent edit layers must be strictly increasing")
		}
	}
	seen := make([]bool, len(grouped))
	for _, head := range grouped {
		if int(head) >= len(grouped) || seen[head] {
			return nil, errors.New("invalid state edit head order")
		}
		seen[head] = true
	}
	for _, data := range [][]float32{bias, gain} {
		for _, v := range data {
			if !(math.Abs(float64(v)) <= math.MaxFloat32) {
				return nil, errors.New("non-finite recurrent edit weight")
			}
		}
	}
	if c.Strength == 0 {
		return nil, nil
	}
	w, heads := int(width), len(grouped)
	p := &StateEdit{target: target, factor: factor, epsilon: c.Epsilon, layers: make(map[int]stateWeights),
		shape: tensor.MustShape(uint64(w), uint64(w), uint64(heads), 1), gainShape: tensor.MustShape(uint64(w), 1, uint64(heads), 1)}
	hash := sha256.New()
	hash.Write([]byte(c.Operator))
	hash.Write([]byte(target.String()))
	for _, v := range []uint32{width, uint32(heads), math.Float32bits(c.Scale), math.Float32bits(c.Strength), math.Float32bits(c.Epsilon)} {
		binaryschema.HashUint64(hash, uint64(v))
	}
	for i, layer := range c.Layers {
		data := stateWeights{bias: make([]float32, w*w*heads), gain: make([]float32, w*heads)}
		for h, source := range grouped {
			for k := range w {
				row := (i*heads+int(source))*w + k
				data.gain[h*w+k] = gain[row]
				for v := range w {
					data.bias[(h*w+v)*w+k] = bias[row*w+v]
				}
			}
		}
		p.layers[int(layer)] = data
		binaryschema.HashUint64(hash, uint64(layer))
		hash.Write(binaryschema.LittleEndian.Float32s(data.bias))
		hash.Write(binaryschema.LittleEndian.Float32s(data.gain))
	}
	copy(p.signature[:], hash.Sum(nil))
	return p, nil
}

func (p *StateEdit) Fits(target artifact.ID, width, heads uint32, layers []uint32) bool {
	if p.target != target || p.shape.Dims[0] != uint64(width) || p.shape.Dims[2] != uint64(heads) || len(layers) != len(p.layers) {
		return false
	}
	for i, layer := range layers {
		if _, ok := p.layers[int(layer)]; !ok || i > 0 && layers[i-1] >= layer {
			return false
		}
	}
	return true
}

func (p *StateEdit) Signature(base [sha256.Size]byte) [sha256.Size]byte {
	if p == nil {
		return base
	}
	return sha256.Sum256(append(base[:], p.signature[:]...))
}

func (p *StateEdit) Apply(b *tensor.Builder, layer int, state *tensor.Tensor) *tensor.Tensor {
	weights, ok := p.layers[layer]
	if !ok {
		return state
	}
	prefix := fmt.Sprintf("blk.%d.state_edit.", layer)
	bias := b.EmbeddedInput(prefix+"bias", p.shape, weights.bias)
	gain := b.EmbeddedInput(prefix+"gain", p.gainShape, weights.gain)
	return b.RecurrentStateEdit(state, bias, gain, p.factor, p.epsilon)
}

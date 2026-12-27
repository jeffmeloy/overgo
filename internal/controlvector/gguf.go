package controlvector

import (
	"bytes"
	"errors"
	"fmt"
	"math"
	"slices"
	"strconv"
	"strings"

	"overgo/internal/binaryschema"
	"overgo/internal/gguf"
)

// Map stores one portable F32 direction per included, one-based layer. Range
// selection and any multi-direction projection are operations on loaded maps.
type Map struct {
	Model      string
	Mode       string
	Layers     int
	Width      int
	Directions map[int][]float32
}

func (m Map) validate() error {
	if m.Width <= 0 || m.Layers < 1 || m.Layers > math.MaxInt32 || len(m.Directions) == 0 ||
		strings.TrimSpace(m.Model) == "" || strings.TrimSpace(m.Model) != m.Model {
		return errors.New("invalid control vector model or dimensions")
	}
	switch m.Mode {
	case "add", "project", "project-pos":
	default:
		return fmt.Errorf("unknown control vector mode %q", m.Mode)
	}
	for layer, row := range m.Directions {
		if layer < 1 || layer > m.Layers || len(row) != m.Width {
			return fmt.Errorf("invalid control vector layer %d or width", layer)
		}
		var norm float64
		for _, v := range row {
			norm += float64(v) * float64(v)
		}
		if !(norm > 0) || math.IsInf(norm, 0) {
			return fmt.Errorf("layer %d has no finite direction", layer)
		}
	}
	return nil
}

// Save writes portable vectors without normalizing away the magnitude for add.
func (m Map) Save(path string) error {
	if err := m.validate(); err != nil {
		return err
	}
	metadata := []gguf.Metadata{
		gguf.StringMetadata("general.architecture", "controlvector"),
		gguf.StringMetadata("controlvector.model_hint", m.Model),
		gguf.Uint32Metadata("controlvector.layer_count", uint32(m.Layers)),
		gguf.StringMetadata("controlvector.mode_hint", m.Mode),
	}
	layers := make([]int, 0, len(m.Directions))
	for layer := range m.Directions {
		layers = append(layers, layer)
	}
	slices.Sort(layers)
	tensors := make([]gguf.TensorData, 0, len(layers))
	for _, layer := range layers {
		tensors = append(tensors, gguf.TensorData{Name: "direction." + strconv.Itoa(layer), Type: gguf.DTypeF32,
			Shape: []uint64{uint64(m.Width)}, Data: bytes.NewReader(binaryschema.LittleEndian.Float32s(m.Directions[layer]))})
	}
	return gguf.WriteFileExclusive(path, metadata, tensors, gguf.WriteOptions{})
}

// Load requires the intended model dimensions before allocating tensor data.
// Older files may omit the mode hint, in which case the operation is addition.
func Load(path, model string, layers, width int) (Map, error) {
	file, err := gguf.Open(path)
	if err != nil {
		return Map{}, err
	}
	defer file.Close()
	arch, _ := file.MetadataValue("general.architecture")
	hint, _ := file.MetadataValue("controlvector.model_hint")
	count, _ := file.MetadataValue("controlvector.layer_count")
	if arch.Data != "controlvector" || hint.Data != model || layers < 1 || layers > math.MaxInt32 ||
		(count.Data != uint32(layers) && count.Data != int32(layers)) || len(file.Tensors) > layers ||
		width < 1 || width > math.MaxInt/binaryschema.Uint32Bytes {
		return Map{}, errors.New("incompatible control vector model or size")
	}
	m := Map{Model: model, Mode: "add", Width: width, Layers: layers, Directions: make(map[int][]float32)}
	if value, ok := file.MetadataValue("controlvector.mode_hint"); ok {
		m.Mode, _ = value.Data.(string)
	}
	for _, tensor := range file.Tensors {
		layer, err := strconv.Atoi(strings.TrimPrefix(tensor.Name, "direction."))
		if err != nil {
			return Map{}, fmt.Errorf("control vector tensor %q: %w", tensor.Name, err)
		}
		if layer < 1 || layer > layers || tensor.Name != "direction."+strconv.Itoa(layer) ||
			tensor.Type != gguf.DTypeF32 || tensor.Dimensions != 1 || tensor.Shape[0] != uint64(width) {
			return Map{}, fmt.Errorf("invalid portable control vector tensor %q", tensor.Name)
		}
		raw := make([]byte, width*binaryschema.Uint32Bytes)
		if err := file.ReadTensorData(tensor, raw); err != nil {
			return Map{}, err
		}
		row := make([]float32, width)
		for i := range row {
			row[i] = binaryschema.LittleEndian.Float32(raw[i*binaryschema.Uint32Bytes:])
		}
		m.Directions[layer] = row
	}
	if err := m.validate(); err != nil {
		return Map{}, err
	}
	return m, nil
}

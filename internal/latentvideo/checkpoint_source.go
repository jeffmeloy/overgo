package latentvideo

import (
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"

	"overgo/internal/binaryschema"
	"overgo/internal/pytorchzip"
	"overgo/internal/safetensors"
	"overgo/internal/tensor/dtype"
	"overgo/internal/tokenizer"
)

// wanCheckpoint is the shared tensor reader implemented by both PyTorch ZIP
// (.pth) checkpoints and ComfyUI repackaged .safetensors files (UMT5 FP8
// scaled and Wan 2.1 VAE BF16).
type wanCheckpoint interface {
	ReadBinding(binding pytorchzip.TensorBinding) ([]float32, error)
	ReadBindingValues(bindings []pytorchzip.TensorBinding) ([][]float32, error)
	ReadBF16(binding pytorchzip.TensorBinding, scratch []uint16) ([]uint16, error)
	ReadTensorRows(binding pytorchzip.TensorBinding, rows []int, cols int) ([]float32, error)
	Close() error
}

// fp8WanCheckpoint is implemented by checkpoints whose matrix tensors are stored
// natively as scaled OCP F8_E4M3FN so they upload directly as dtype.F8E4M3
// without widening to BF16.
type fp8WanCheckpoint interface {
	IsFP8(name string) bool
	ReadF8E4M3(binding pytorchzip.TensorBinding) ([]byte, error)
}

// isSafetensorsPath reports whether path names a single .safetensors file.
func isSafetensorsPath(path string) bool {
	return strings.EqualFold(filepath.Ext(path), ".safetensors")
}

// mapUMT5KeyToAuthors maps ComfyUI/HuggingFace UMT5 tensor names onto the
// canonical authors' Wan UMT5 naming contract.
func mapUMT5KeyToAuthors(key string) (string, bool) {
	switch key {
	case "shared.weight":
		return "token_embedding.weight", true
	case "encoder.final_layer_norm.weight":
		return "norm.weight", true
	}
	rest, ok := strings.CutPrefix(key, "encoder.block.")
	if !ok {
		return "", false
	}
	block, suffix, ok := strings.Cut(rest, ".")
	if !ok {
		return "", false
	}
	switch suffix {
	case "layer.0.layer_norm.weight":
		return "blocks." + block + ".norm1.weight", true
	case "layer.0.SelfAttention.q.weight":
		return "blocks." + block + ".attn.q.weight", true
	case "layer.0.SelfAttention.k.weight":
		return "blocks." + block + ".attn.k.weight", true
	case "layer.0.SelfAttention.v.weight":
		return "blocks." + block + ".attn.v.weight", true
	case "layer.0.SelfAttention.o.weight":
		return "blocks." + block + ".attn.o.weight", true
	case "layer.0.SelfAttention.relative_attention_bias.weight":
		return "blocks." + block + ".pos_embedding.embedding.weight", true
	case "layer.1.layer_norm.weight":
		return "blocks." + block + ".norm2.weight", true
	case "layer.1.DenseReluDense.wi_0.weight":
		return "blocks." + block + ".ffn.gate.0.weight", true
	case "layer.1.DenseReluDense.wi_1.weight":
		return "blocks." + block + ".ffn.fc1.weight", true
	case "layer.1.DenseReluDense.wo.weight":
		return "blocks." + block + ".ffn.fc2.weight", true
	default:
		return "", false
	}
}

// readWanCatalog reads the tensor metadata catalog from either a PyTorch ZIP
// (.pth) file or a repackaged ComfyUI .safetensors file, normalizing ComfyUI
// UMT5 names and storage classes onto the shared Wan planner contract.
func readWanCatalog(path string) ([]pytorchzip.TensorMeta, error) {
	if !isSafetensorsPath(path) {
		catalog, err := pytorchzip.ReadCatalog(path)
		if err != nil {
			return nil, err
		}
		return catalog.Tensors, nil
	}
	source, err := safetensors.OpenFile(path)
	if err != nil {
		return nil, err
	}
	defer source.Close()
	_, isUMT5 := source.Tensors["shared.weight"]
	metas := make([]pytorchzip.TensorMeta, 0, len(source.Tensors))
	for name, t := range source.Tensors {
		canonical := name
		storage := pytorchzip.Float32StorageClass()
		if isUMT5 {
			if strings.HasSuffix(name, ".scale_weight") || name == "scaled_fp8" || name == "spiece_model" {
				continue
			}
			mapped, ok := mapUMT5KeyToAuthors(name)
			if !ok {
				return nil, fmt.Errorf("wan safetensors catalog: unexpected UMT5 tensor %q", name)
			}
			canonical = mapped
			storage = pytorchzip.BFloat16StorageClass()
		}
		shape := make([]int64, len(t.Shape))
		for i, dim := range t.Shape {
			shape[i] = int64(dim)
		}
		stride := make([]int64, len(shape))
		nextStride := int64(1)
		for i := len(shape) - 1; i >= 0; i-- {
			stride[i] = nextStride
			nextStride *= shape[i]
		}
		numel := int64(t.Elements())
		metas = append(metas, pytorchzip.TensorMeta{
			Name:        canonical,
			DType:       storage,
			StorageKey:  name,
			StorageSize: numel,
			Shape:       shape,
			Stride:      stride,
			Numel:       numel,
		})
	}
	slices.SortFunc(metas, func(a, b pytorchzip.TensorMeta) int { return strings.Compare(a.Name, b.Name) })
	return metas, nil
}

// openWanCheckpoint opens either a PyTorch ZIP (.pth) or a ComfyUI
// .safetensors checkpoint through the shared wanCheckpoint contract.
func openWanCheckpoint(path string) (wanCheckpoint, error) {
	if !isSafetensorsPath(path) {
		return pytorchzip.Open(path)
	}
	source, err := safetensors.OpenFile(path)
	if err != nil {
		return nil, err
	}
	_, isUMT5 := source.Tensors["shared.weight"]
	tensors := make(map[string]safetensors.Tensor, len(source.Tensors))
	scales := map[string]safetensors.Tensor{}
	for name, t := range source.Tensors {
		if isUMT5 {
			if strings.HasSuffix(name, ".scale_weight") || name == "scaled_fp8" || name == "spiece_model" {
				continue
			}
			mapped, ok := mapUMT5KeyToAuthors(name)
			if !ok {
				_ = source.Close()
				return nil, fmt.Errorf("wan safetensors open: unexpected UMT5 tensor %q", name)
			}
			tensors[mapped] = t
			if t.DType == "F8_E4M3" {
				scaleName := strings.TrimSuffix(name, ".weight") + ".scale_weight"
				scaleTensor, ok := source.Tensors[scaleName]
				if !ok {
					_ = source.Close()
					return nil, fmt.Errorf("wan safetensors open: FP8 tensor %q missing %s", name, scaleName)
				}
				scales[mapped] = scaleTensor
			}
			continue
		}
		tensors[name] = t
	}
	return &safetensorsCheckpoint{source: source, tensors: tensors, scales: scales}, nil
}

type safetensorsCheckpoint struct {
	source  *safetensors.Source
	tensors map[string]safetensors.Tensor
	scales  map[string]safetensors.Tensor
}

// Close releases the underlying safetensors checkpoint handle once.
func (c *safetensorsCheckpoint) Close() error {
	if c == nil || c.source == nil {
		return nil
	}
	return closeField(&c.source)
}

func closeField[T interface {
	comparable
	Close() error
}](slot *T) error {
	var zero T
	if *slot == zero {
		return nil
	}
	held := *slot
	*slot = zero
	return held.Close()
}

func (c *safetensorsCheckpoint) readScale(name string) (float32, error) {
	scaleTensor, ok := c.scales[name]
	if !ok {
		return 1, nil
	}
	vals, err := safetensors.ReadF32(scaleTensor)
	if err != nil || len(vals) != 1 {
		return 0, fmt.Errorf("wan safetensors scale %s: len=%d err=%v", name, len(vals), err)
	}
	return vals[0], nil
}

// ReadBinding decodes one bound tensor to float32, applying scaled FP8 dequantization when stored as F8_E4M3.
func (c *safetensorsCheckpoint) ReadBinding(binding pytorchzip.TensorBinding) ([]float32, error) {
	t, ok := c.tensors[binding.Meta.Name]
	if !ok {
		return nil, fmt.Errorf("wan safetensors: missing tensor %s", binding.Meta.Name)
	}
	if t.DType == "F8_E4M3" {
		scale, err := c.readScale(binding.Meta.Name)
		if err != nil {
			return nil, err
		}
		raw := make([]byte, t.Size())
		if _, err := io.ReadFull(t.Reader(), raw); err != nil {
			return nil, err
		}
		out := make([]float32, len(raw))
		for i, b := range raw {
			out[i] = dtype.F8E4M3ToFloat32(b) * scale
		}
		return out, nil
	}
	return safetensors.ReadF32(t)
}

// ReadBindingValues decodes a slice of bound tensors in order.
func (c *safetensorsCheckpoint) ReadBindingValues(bindings []pytorchzip.TensorBinding) ([][]float32, error) {
	out := make([][]float32, len(bindings))
	for i, binding := range bindings {
		vals, err := c.ReadBinding(binding)
		if err != nil {
			return nil, err
		}
		out[i] = vals
	}
	return out, nil
}

// IsFP8 reports whether the named canonical tensor is stored natively as F8_E4M3.
func (c *safetensorsCheckpoint) IsFP8(name string) bool {
	t, ok := c.tensors[name]
	return ok && t.DType == "F8_E4M3"
}

// ReadF8E4M3 reads a scaled F8_E4M3 matrix into dtype.F8E4M3 device layout:
// rows*inner raw E4M3FN bytes followed by rows F32 output-row scales.
func (c *safetensorsCheckpoint) ReadF8E4M3(binding pytorchzip.TensorBinding) ([]byte, error) {
	t, ok := c.tensors[binding.Meta.Name]
	if !ok {
		return nil, fmt.Errorf("wan safetensors: missing tensor %s", binding.Meta.Name)
	}
	if t.DType != "F8_E4M3" || len(t.Shape) != 2 {
		return nil, fmt.Errorf("wan safetensors: %s is %s shape %v, want 2D F8_E4M3", binding.Meta.Name, t.DType, t.Shape)
	}
	scale, err := c.readScale(binding.Meta.Name)
	if err != nil {
		return nil, err
	}
	payloadBytes := int(t.Size())
	rows := int(t.Shape[0])
	out := make([]byte, payloadBytes+rows*binaryschema.Uint32Bytes)
	if _, err := io.ReadFull(t.Reader(), out[:payloadBytes]); err != nil {
		return nil, err
	}
	scaleBits := math.Float32bits(scale)
	for row := range rows {
		binary.LittleEndian.PutUint32(out[payloadBytes+row*binaryschema.Uint32Bytes:], scaleBits)
	}
	return out, nil
}

// ReadBF16 decodes one bound tensor into BF16 storage, dequantizing F8_E4M3 scales on load.
func (c *safetensorsCheckpoint) ReadBF16(binding pytorchzip.TensorBinding, scratch []uint16) ([]uint16, error) {
	t, ok := c.tensors[binding.Meta.Name]
	if !ok {
		return nil, fmt.Errorf("wan safetensors: missing tensor %s", binding.Meta.Name)
	}
	count := int(t.Elements())
	if cap(scratch) < count {
		scratch = make([]uint16, count)
	} else {
		scratch = scratch[:count]
	}
	switch t.DType {
	case "BF16":
		raw := make([]byte, t.Size())
		if _, err := io.ReadFull(t.Reader(), raw); err != nil {
			return nil, err
		}
		for i := range count {
			scratch[i] = binary.LittleEndian.Uint16(raw[i*binaryschema.Uint16Bytes:])
		}
		return scratch, nil
	case "F8_E4M3":
		scale, err := c.readScale(binding.Meta.Name)
		if err != nil {
			return nil, err
		}
		raw := make([]byte, t.Size())
		if _, err := io.ReadFull(t.Reader(), raw); err != nil {
			return nil, err
		}
		for i, b := range raw {
			scratch[i] = dtype.Float32ToBF16(dtype.F8E4M3ToFloat32(b) * scale)
		}
		return scratch, nil
	default:
		vals, err := safetensors.ReadF32(t)
		if err != nil {
			return nil, err
		}
		for i, v := range vals {
			scratch[i] = dtype.Float32ToBF16(v)
		}
		return scratch, nil
	}
}

// ReadTensorRows reads selected embedding rows from a 2D safetensors weight matrix as float32.
func (c *safetensorsCheckpoint) ReadTensorRows(binding pytorchzip.TensorBinding, rows []int, cols int) ([]float32, error) {
	t, ok := c.tensors[binding.Meta.Name]
	if !ok {
		return nil, fmt.Errorf("wan safetensors: missing tensor %s", binding.Meta.Name)
	}
	if len(t.Shape) != 2 || int(t.Shape[1]) != cols {
		return nil, fmt.Errorf("wan safetensors: %s shape %v incompatible with cols=%d", binding.Meta.Name, t.Shape, cols)
	}
	elemBytes := int64(binaryschema.Uint16Bytes)
	if t.DType == "F32" {
		elemBytes = binaryschema.Uint32Bytes
	}
	rowBytes := int64(cols) * elemBytes
	buf := make([]byte, rowBytes)
	out := make([]float32, len(rows)*cols)
	for i, row := range rows {
		if row < 0 || uint64(row) >= t.Shape[0] {
			return nil, fmt.Errorf("wan safetensors: row %d out of range [0,%d)", row, t.Shape[0])
		}
		if _, err := t.ReadAt(buf, int64(row)*rowBytes); err != nil {
			return nil, err
		}
		dst := out[i*cols : (i+1)*cols]
		switch t.DType {
		case "F16":
			for col := range cols {
				dst[col] = dtype.Float16ToFloat32(binary.LittleEndian.Uint16(buf[col*binaryschema.Uint16Bytes:]))
			}
		case "BF16":
			for col := range cols {
				dst[col] = dtype.BF16ToFloat32(binary.LittleEndian.Uint16(buf[col*binaryschema.Uint16Bytes:]))
			}
		case "F32":
			for col := range cols {
				dst[col] = math.Float32frombits(binary.LittleEndian.Uint32(buf[col*binaryschema.Uint32Bytes:]))
			}
		default:
			return nil, fmt.Errorf("wan safetensors: unsupported embedding row dtype %s", t.DType)
		}
	}
	return out, nil
}

// loadEmbeddedSentencePieceTokenizer extracts the spiece_model U8 tensor from
// a repackaged ComfyUI UMT5 safetensors file and builds a fixed-length unigram
// tokenizer over the shared SentencePiece parser.
func loadEmbeddedSentencePieceTokenizer(checkpoint string, length int) (*fixedUnigramTokenizer, error) {
	source, err := safetensors.OpenFile(checkpoint)
	if err != nil {
		return nil, err
	}
	defer source.Close()
	sp, ok := source.Tensors["spiece_model"]
	if !ok {
		return nil, fmt.Errorf("fixed unigram tokenizer: %s carries no embedded spiece_model", filepath.Base(checkpoint))
	}
	raw := make([]byte, sp.Size())
	if _, err := io.ReadFull(sp.Reader(), raw); err != nil {
		return nil, err
	}
	tmp, err := os.CreateTemp("", "overgo-spiece-*.model")
	if err != nil {
		return nil, err
	}
	tmpPath := tmp.Name()
	defer os.Remove(tmpPath)
	if _, err := tmp.Write(raw); err != nil {
		_ = tmp.Close()
		return nil, err
	}
	if err := tmp.Close(); err != nil {
		return nil, err
	}
	pieces, unkID, err := tokenizer.ReadSentencePieceModel(tmpPath)
	if err != nil {
		return nil, err
	}
	table, err := tokenizer.NewUnigram(pieces, unkID)
	if err != nil {
		return nil, err
	}
	padID, padOK := table.PieceID("<pad>")
	endID, endOK := table.PieceID("</s>")
	if !padOK || !endOK {
		return nil, errors.New("fixed unigram tokenizer: embedded spiece_model missing <pad> or </s>")
	}
	return &fixedUnigramTokenizer{table: table, length: length, padID: padID, endID: endID, preserveWidth: true}, nil
}

// openDenoiserSource opens either a model directory (authors' layout) or a
// single ComfyUI repackaged .safetensors file, stripping the ComfyUI
// "model.diffusion_model." prefix when present so all Wan loaders consume one
// canonical tensor name contract.
func openDenoiserSource(path string) (*safetensors.Source, error) {
	info, err := os.Stat(path)
	if err != nil {
		return nil, err
	}
	var source *safetensors.Source
	if info.IsDir() {
		source, err = safetensors.OpenSource(path)
	} else {
		source, err = safetensors.OpenFile(path)
	}
	if err != nil {
		return nil, err
	}
	const comfyPrefix = "model.diffusion_model."
	if _, prefixed := source.Tensors[comfyPrefix+"patch_embedding.weight"]; !prefixed {
		return source, nil
	}
	stripped := make(map[string]safetensors.Tensor, len(source.Tensors))
	for name, t := range source.Tensors {
		stripped[strings.TrimPrefix(name, comfyPrefix)] = t
	}
	return source.Retensored(stripped), nil
}

package safetensors

import (
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"math"
	"unsafe"

	"overgo/internal/binaryschema"
	"overgo/internal/tensor/dtype"
)

const f32PromotionBufferBytes = 1 << 20

// F32Reader: stream F32, F16, or BF16 payload as F32.
func F32Reader(tensor Tensor) (io.Reader, error) {
	return PromoteF32Reader(tensor.Reader(), tensor.DType)
}

// ReadF32 promotes one tensor into its final F32 slab without a tensor-sized
// byte copy.
func ReadF32(tensor Tensor) ([]float32, error) {
	switch tensor.DType {
	case "F32", "F16", "BF16":
	default:
		return nil, fmt.Errorf("safetensors: cannot promote %s to F32", tensor.DType)
	}
	elements := tensor.Elements()
	count := int(elements)
	if count < 0 || uint64(count) != elements {
		return nil, errors.New("safetensors: tensor is too large for host memory")
	}
	values := make([]float32, count)
	slab := unsafe.Slice((*byte)(unsafe.Pointer(unsafe.SliceData(values))), count*binaryschema.Uint32Bytes)
	if tensor.DType == "F32" {
		if _, err := io.ReadFull(tensor.Reader(), slab); err != nil {
			return nil, err
		}
		if !nativeLittleEndian() {
			for i := range values {
				values[i] = math.Float32frombits(binary.LittleEndian.Uint32(slab[i*binaryschema.Uint32Bytes:]))
			}
		}
		return values, nil
	}
	// Read each block into the upper half of its destination. At element i
	// the input starts at 2*(batch+i), at or beyond the write at 4*i.
	// Expanding forwards never touches the next unread word.
	for offset := 0; offset < count; {
		batch := min(count-offset, f32PromotionBufferBytes/binaryschema.Uint16Bytes)
		end := offset + batch
		payload := slab[end*binaryschema.Uint32Bytes-batch*binaryschema.Uint16Bytes : end*binaryschema.Uint32Bytes]
		if _, err := tensor.ReadAt(payload, int64(offset)*binaryschema.Uint16Bytes); err != nil {
			return nil, err
		}
		decodeHalf(values[offset:end], payload, tensor.DType)
		offset = end
	}
	return values, nil
}

// decodeHalf expands a block of little-endian half words with one format choice per block.
func decodeHalf(dst []float32, payload []byte, kind string) {
	if kind == "BF16" {
		for i := range dst {
			dst[i] = dtype.BF16ToFloat32(binary.LittleEndian.Uint16(payload[i*binaryschema.Uint16Bytes:]))
		}
		return
	}
	for i := range dst {
		dst[i] = dtype.Float16ToFloat32(binary.LittleEndian.Uint16(payload[i*binaryschema.Uint16Bytes:]))
	}
}

// F32Selection controls materialization and retained shape inventory.
type F32Selection struct {
	Keep         func(string) bool
	RetainShapes bool
}

// F32Catalog owns selected F32 values and optional host shapes.
type F32Catalog struct {
	Values map[string][]float32
	Shapes map[string][]int
}

// MaterializeF32 decodes selected tensors once.
func (s *Source) MaterializeF32(selection F32Selection) (F32Catalog, error) {
	if s == nil {
		return F32Catalog{}, errors.New("safetensors: nil source")
	}
	catalog := F32Catalog{Values: make(map[string][]float32)}
	if selection.Keep == nil {
		catalog.Values = make(map[string][]float32, len(s.Tensors))
	}
	if selection.RetainShapes {
		catalog.Shapes = make(map[string][]int)
		if selection.Keep == nil {
			catalog.Shapes = make(map[string][]int, len(s.Tensors))
		}
	}
	for _, name := range s.Names() {
		if selection.Keep != nil && !selection.Keep(name) {
			continue
		}
		tensor := s.Tensors[name]
		if selection.RetainShapes {
			shape, err := hostShape(name, tensor.Shape)
			if err != nil {
				return F32Catalog{}, err
			}
			catalog.Shapes[name] = shape
		}
		decoded, err := ReadF32(tensor)
		if err != nil {
			return F32Catalog{}, fmt.Errorf("safetensors: tensor %q: %w", name, err)
		}
		catalog.Values[name] = decoded
	}
	return catalog, nil
}

func nativeLittleEndian() bool {
	word := uint16(1)
	return *(*byte)(unsafe.Pointer(&word)) == 1
}

// ReadBF16 retains one BF16 tensor in native word storage.
func ReadBF16(tensor Tensor) ([]uint16, error) {
	if tensor.DType != "BF16" {
		return nil, fmt.Errorf("safetensors: cannot read %s as BF16", tensor.DType)
	}
	elements := tensor.Elements()
	count := int(elements)
	if count < 0 || uint64(count) != elements {
		return nil, errors.New("safetensors: tensor is too large for host memory")
	}
	values := make([]uint16, count)
	payload := unsafe.Slice((*byte)(unsafe.Pointer(unsafe.SliceData(values))), count*binaryschema.Uint16Bytes)
	if _, err := io.ReadFull(tensor.Reader(), payload); err != nil {
		return nil, err
	}
	if !nativeLittleEndian() {
		for i := range values {
			values[i] = binary.LittleEndian.Uint16(payload[i*binaryschema.Uint16Bytes:])
		}
	}
	return values, nil
}

// PromoteF32Reader: stream one floating storage type as F32.
func PromoteF32Reader(source io.Reader, dataType string) (io.Reader, error) {
	switch dataType {
	case "F32":
		return source, nil
	case "F16", "BF16":
		return &f32Reader{source: source, bf16: dataType == "BF16"}, nil
	default:
		return nil, fmt.Errorf("safetensors: cannot promote %s to F32", dataType)
	}
}

type f32Reader struct {
	source io.Reader
	bf16   bool
	input  []byte
	output []byte
	offset int
}

func (r *f32Reader) Read(destination []byte) (int, error) {
	written := 0
	for len(destination) > 0 {
		if r.offset < len(r.output) {
			count := copy(destination, r.output[r.offset:])
			r.offset += count
			written += count
			destination = destination[count:]
			continue
		}
		if r.input == nil {
			r.input = make([]byte, f32PromotionBufferBytes)
		}
		count, err := r.source.Read(r.input)
		if count%binaryschema.Uint16Bytes != 0 {
			return written, errors.New("safetensors: 16-bit source returned a partial element")
		}
		if count > 0 {
			size := count * binaryschema.Uint32Bytes / binaryschema.Uint16Bytes
			if cap(r.output) < size {
				r.output = make([]byte, size)
			} else {
				r.output = r.output[:size]
			}
			for index := 0; index < count/binaryschema.Uint16Bytes; index++ {
				word := binary.LittleEndian.Uint16(r.input[index*binaryschema.Uint16Bytes:])
				var value float32
				if r.bf16 {
					value = dtype.BF16ToFloat32(word)
				} else {
					value = dtype.Float16ToFloat32(word)
				}
				binary.LittleEndian.PutUint32(r.output[index*binaryschema.Uint32Bytes:], math.Float32bits(value))
			}
			r.offset = 0
			continue
		}
		if err != nil {
			if written > 0 && errors.Is(err, io.EOF) {
				return written, nil
			}
			return written, err
		}
		return written, io.ErrNoProgress
	}
	return written, nil
}

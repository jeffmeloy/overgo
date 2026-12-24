package model

import (
	"fmt"
	"slices"
	"strings"

	"overgo/internal/gguf"
	"overgo/internal/gguftest"
	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
)

// floatInput is builder's F32 input name of shape.
func floatInput(builder *tensor.Builder, name string, shape ...uint64) *tensor.Tensor {
	return builder.Input(name, dtype.F32, tensor.MustShape(shape...))
}

// tensorInfos are F32 tensors, each written as its name followed by its dimensions; a gguf.TensorInfo among them is
// taken as it is. The list has no spare capacity, as a literal has none, so two appends to it do not share an array.
func tensorInfos(entries ...any) []gguf.TensorInfo {
	var infos []gguf.TensorInfo
	var name string
	var shape []uint64
	named := false
	flush := func() {
		if named {
			infos = append(infos, tensorInfo(name, shape...))
		}
		named, shape = false, nil
	}
	for _, entry := range entries {
		switch entry := entry.(type) {
		case string:
			flush()
			name, named = entry, true
		case gguf.TensorInfo:
			flush()
			infos = append(infos, entry)
		case int:
			shape = append(shape, uint64(entry))
		case uint64:
			shape = append(shape, entry)
		default:
			panic(fmt.Sprintf("tensorInfos: a %T is neither a tensor's name, a dimension nor a tensor", entry))
		}
	}
	flush()
	return slices.Clip(infos)
}

// archMetadata is architecture's metadata, written as keys each followed by its value, after general.architecture
// where architecture is named. A key that starts with a dot is the architecture's own. A value's GGUF type is its Go
// type's, and a number written bare is the usual one: an integer a uint32, a float a float32. A gguf.Metadata among
// them is taken as it is, for an entry whose declared type is not its value's. The list has no spare capacity.
func archMetadata(architecture string, entries ...any) []gguf.Metadata {
	var list []gguf.Metadata
	if architecture != "" {
		list = append(list, metadata("general.architecture", gguf.ValueTypeString, architecture))
	}
	key, keyed := "", false
	for _, entry := range entries {
		switch ready, isEntry := entry.(gguf.Metadata); {
		case keyed:
			list, keyed = append(list, typedMetadata(key, entry)), false
		case isEntry:
			list = append(list, ready)
		default:
			key, keyed = entry.(string), true
			if strings.HasPrefix(key, ".") {
				key = architecture + key
			}
		}
	}
	if keyed {
		panic("archMetadata: " + key + " has no value")
	}
	return slices.Clip(list)
}

// typedMetadata is key's entry holding value under the GGUF type of value's Go type.
func typedMetadata(key string, value any) gguf.Metadata {
	array := func(element gguf.ValueType) gguf.Metadata { return gguftest.Array(key, element, value) }
	switch value := value.(type) {
	case int:
		return metadata(key, gguf.ValueTypeUint32, uint32(value))
	case float64:
		return metadata(key, gguf.ValueTypeFloat32, float32(value))
	case uint32:
		return metadata(key, gguf.ValueTypeUint32, value)
	case float32:
		return metadata(key, gguf.ValueTypeFloat32, value)
	case string:
		return metadata(key, gguf.ValueTypeString, value)
	case bool:
		return metadata(key, gguf.ValueTypeBool, value)
	case int32:
		return metadata(key, gguf.ValueTypeInt32, value)
	case uint64:
		return metadata(key, gguf.ValueTypeUint64, value)
	case []string:
		return array(gguf.ValueTypeString)
	case []int32:
		return array(gguf.ValueTypeInt32)
	case []uint32:
		return array(gguf.ValueTypeUint32)
	case []uint64:
		return array(gguf.ValueTypeUint64)
	case []float32:
		return array(gguf.ValueTypeFloat32)
	case []bool:
		return array(gguf.ValueTypeBool)
	}
	panic(fmt.Sprintf("archMetadata: %s holds a %T, whose GGUF type is not known from it", key, value))
}

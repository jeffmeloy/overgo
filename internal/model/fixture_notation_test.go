package model

import (
	"fmt"
	"slices"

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

// archMetadata is architecture's metadata in the notation gguftest.Entries reads.
func archMetadata(architecture string, entries ...any) []gguf.Metadata {
	return gguftest.Entries(architecture, entries...)
}

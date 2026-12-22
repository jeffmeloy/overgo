package comfyquant

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"slices"
	"strings"

	"overgo/internal/checked"
	"overgo/internal/safetensors"
	"overgo/internal/tensor/dtype"
)

func scalarScale(source *safetensors.Source, name string) (float32, error) {
	scale := source.Tensors[name]
	if scale.DType != "F32" || len(scale.Shape) != 0 {
		return 0, fmt.Errorf("comfyquant: expected F32 scalar %s", name)
	}
	values, err := safetensors.ReadF32(scale)
	if err != nil {
		return 0, err
	}
	if !checked.PositiveFinite32(values[0]) {
		return 0, fmt.Errorf("comfyquant: invalid %s = %g", name, values[0])
	}
	return values[0], nil
}

// ReadFP8 fills a native F8E4M3 matrix, repeating the single ComfyUI
// weight_scale for every output row. Linear in stable-diffusion.cpp
// 532d2c15c4 ggml_block.hpp applies this scale to each output channel.
func ReadFP8(source *safetensors.Source, name string, dst []byte) error {
	w := source.Tensors[name]
	_, width, err := safetensors.MatrixShape(w)
	if err != nil {
		return err
	}
	size, err := dtype.F8E4M3.StorageBytes(w.Elements(), width)
	if err != nil {
		return err
	}
	if w.DType != "F8_E4M3" || uint64(len(dst)) != size {
		return fmt.Errorf("comfyquant: invalid FP8 matrix or destination for %s", name)
	}
	scaleName := name + "_scale"
	if _, ok := source.Tensors[scaleName]; !ok {
		// FLUX.1 and T5 store the same scalar under ComfyUI's older name.
		scaleName = strings.TrimSuffix(name, ".weight") + ".scale_weight"
	}
	scale, err := scalarScale(source, scaleName)
	if err != nil {
		return err
	}
	if err := w.ReadPayload(dst[:w.Size()], 0); err != nil {
		return err
	}
	for at := int(w.Size()); at < len(dst); at += 4 {
		binary.LittleEndian.PutUint32(dst[at:], math.Float32bits(scale))
	}
	return nil
}

// DecodeNVFP4 expands a ComfyUI packed matrix into little-endian BF16.
// comfy_kitchen 0.2.42 eager dequantize_nvfp4 reads the high nibble first
// and computes the global scale, combined scale and output in BF16.
func DecodeNVFP4(source *safetensors.Source, name string, dst []byte) error {
	w := source.Tensors[name]
	rows, packed, err := safetensors.MatrixShape(w)
	if err != nil {
		return err
	}
	if w.DType != "U8" || packed%8 != 0 || len(dst)%4 != 0 || uint64(len(dst)/4) != w.Elements() {
		return fmt.Errorf("comfyquant: invalid NVFP4 matrix or destination for %s", name)
	}
	meta := source.Tensors[strings.TrimSuffix(name, ".weight")+recordSuffix]
	var declared record
	if meta.DType != "U8" || json.NewDecoder(meta.Reader()).Decode(&declared) != nil || declared.Format != "nvfp4" {
		return fmt.Errorf("comfyquant: %s lacks an nvfp4 declaration", name)
	}
	scale, err := scalarScale(source, name+"_scale_2")
	if err != nil {
		return err
	}
	scale = dtype.RoundBF16(scale)
	// float_utils.from_blocked stores 128 rows by four groups of 16
	// weights per tile, with rows interleaved in four sets of 32.
	const tileRows, tileCols = 128, 4
	blocks := int(packed / 8)
	tiles := (blocks + tileCols - 1) / tileCols
	scales := source.Tensors[name+"_scale"]
	shape := []uint64{(rows + tileRows - 1) / tileRows * tileRows, uint64(tiles * tileCols)}
	if scales.DType != "F8_E4M3" || !slices.Equal(scales.Shape, shape) {
		return fmt.Errorf("comfyquant: expected %s_scale as F8_E4M3 %v", name, shape)
	}
	// Expand forwards from the tail of the destination. Each byte is
	// consumed before its four output bytes can overwrite unread data.
	raw := dst[len(dst)-int(w.Size()):]
	if _, err := w.ReadAt(raw, 0); err != nil {
		return err
	}
	table := make([]byte, scales.Size())
	if _, err := scales.ReadAt(table, 0); err != nil {
		return err
	}
	e2m1 := [...]float32{0, .5, 1, 1.5, 2, 3, 4, 6, 0, -.5, -1, -1.5, -2, -3, -4, -6}
	// Each matrix has a single global scale. Cache a pair of BF16 words
	// for each packed byte under each block scale actually encountered.
	var pairs [256][256]uint32
	var ready [256]bool
	for row := range int(rows) {
		for block := range blocks {
			tile := (row/tileRows)*tiles + block/tileCols
			at := tile*tileRows*tileCols + (row%32*4+row%tileRows/32)*tileCols + block%tileCols
			key := table[at]
			lookup := &pairs[key]
			if !ready[key] {
				factor := dtype.RoundBF16(scale * dtype.F8E4M3ToFloat32(key))
				if !checked.NonNegativeFinite32(factor) {
					return fmt.Errorf("comfyquant: invalid %s_scale at %d", name, at)
				}
				for pair := range lookup {
					hi := dtype.Float32ToBF16(e2m1[pair>>4] * factor)
					lo := dtype.Float32ToBF16(e2m1[pair&15] * factor)
					lookup[pair] = uint32(hi) | uint32(lo)<<16
				}
				ready[key] = true
			}
			start := (row*blocks + block) * 8
			for i := start; i < start+8; i++ {
				binary.LittleEndian.PutUint32(dst[4*i:], lookup[raw[i]])
			}
		}
	}
	return nil
}

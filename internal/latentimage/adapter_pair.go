package latentimage

import (
	"errors"

	"overgo/internal/artifact"
	"overgo/internal/checked"
	"overgo/internal/safetensors"
)

// ReadAdapterPair reads one unfused projection in rank-major order at unit
// strength, incorporating the adapter's scale into its output factors.
func ReadAdapterPair(path, site string) (id artifact.ID, down, up [][]float64, err error) {
	a, err := readMediaAdapter(path)
	if err != nil {
		return id, nil, nil, err
	}
	patch, ok := a.lowRank[site]
	if !ok || patch.split || patch.in == 0 || patch.out == 0 {
		return id, nil, nil, errors.New("media adapter: expected one whole projection")
	}
	id, err = artifact.ParseID(a.content)
	if err != nil {
		return id, nil, nil, err
	}
	src, err := safetensors.OpenFile(path)
	if err != nil {
		return id, nil, nil, err
	}
	defer func() { err = errors.Join(err, src.Close()) }()
	x, err := safetensors.ReadF32(src.Tensors[patch.down])
	if err != nil {
		return id, nil, nil, err
	}
	y, err := safetensors.ReadF32(src.Tensors[patch.up])
	if err != nil {
		return id, nil, nil, err
	}
	rank, in, out := int(patch.rank), int(patch.in), int(patch.out)
	if checked.Length(x, rank, in) != nil || checked.Length(y, out, rank) != nil || !checked.AllFinite32(x) || !checked.AllFinite32(y) || !checked.Finite64(patch.scale) {
		return id, nil, nil, errors.New("media adapter: invalid factors")
	}
	for r := range rank {
		left, right := make([]float64, in), make([]float64, out)
		for i := range left {
			left[i] = float64(x[r*in+i])
		}
		for j := range right {
			right[j] = float64(y[j*rank+r]) * patch.scale
		}
		down = append(down, left)
		up = append(up, right)
	}
	return id, down, up, nil
}

// SaveAdapterPair writes a single unmerged BF16 patch with unit scale.
func SaveAdapterPair(path, site string, down, up [][]float64) error {
	rank := len(down)
	if rank == 0 || len(up) != rank || site == "" || fusedJointQKV(site) {
		return errors.New("media adapter: missing projection or mismatched rank")
	}
	in, out := len(down[0]), len(up[0])
	x, y := make([]float32, rank*in), make([]float32, rank*out)
	for r := range rank {
		if len(down[r]) != in || len(up[r]) != out {
			return errors.New("media adapter: ragged factors")
		}
		for i, v := range down[r] {
			x[r*in+i] = float32(v)
		}
		for j, v := range up[r] {
			y[j*rank+r] = float32(v)
		}
	}
	if !checked.AllFinite32(x) || !checked.AllFinite32(y) {
		return errors.New("media adapter: invalid export")
	}
	a, b := site+adapterAKey, site+adapterBKey
	return safetensors.SaveTyped(path, map[string][]float32{a: x, b: y}, map[string][]int{a: {rank, in}, b: {out, rank}}, map[string]string{a: "BF16", b: "BF16"}, nil)
}

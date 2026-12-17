package latentimage

import (
	"crypto/sha256"
	"errors"
	"fmt"
	"io"
	"maps"
	"path/filepath"
	"slices"
	"strings"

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

// ReplaceAdapterPair assembles a new adapter in destination from two frozen
// files. The single exported pair has already absorbed the teacher scale.
func ReplaceAdapterPair(parent, patch, site, destination string, teacher, export artifact.ID) (artifact.ID, int, error) {
	a, err := readMediaAdapter(parent)
	if err != nil || a.content != teacher.String() {
		return artifact.ID{}, 0, errors.Join(err, errors.New("media adapter: changed parent"))
	}
	edit, err := readMediaAdapter(patch)
	if err != nil || edit.content != export.String() {
		return artifact.ID{}, 0, errors.Join(err, errors.New("media adapter: changed export"))
	}
	return a.replacePair(edit, site, destination)
}

// checkedSource binds the exact handles used for copying to the parsed adapter.
func (a *mediaAdapter) checkedSource() (*safetensors.Source, error) {
	id, err := artifact.ParseID(a.content)
	if err != nil {
		return nil, err
	}
	src, err := safetensors.OpenFile(a.path)
	if err != nil {
		return nil, err
	}
	digests, err := src.ShardDigests()
	if err != nil || len(digests) != 1 || digests[0].Digest != id.Digest() {
		return nil, errors.Join(err, src.Close(), errors.New("media adapter: source bytes changed"))
	}
	return src, nil
}

func (a *mediaAdapter) replacePair(edit *mediaAdapter, site, destination string) (id artifact.ID, kept int, err error) {
	old, next := a.lowRank[site], edit.lowRank[site]
	if old.split || next.split || next.scale != 1 || next.rank >= old.rank || next.in == 0 || next.out == 0 || old.in != next.in || old.out != next.out {
		return id, 0, errors.New("media adapter: expected a smaller whole pair at the same projection")
	}
	parent, err := a.checkedSource()
	if err != nil {
		return id, 0, err
	}
	defer func() { err = errors.Join(err, parent.Close()) }()
	patch, err := edit.checkedSource()
	if err != nil {
		return id, 0, err
	}
	defer func() { err = errors.Join(err, patch.Close()) }()
	if len(patch.Tensors) != 2 || patch.Tensors[next.down].DType != "BF16" || patch.Tensors[next.up].DType != "BF16" {
		return id, 0, errors.New("media adapter: expected only two BF16 factors")
	}
	shard := safetensors.StreamingShardSpec{Name: filepath.Base(a.path)}
	meta := maps.Clone(parent.Metadata[shard.Name])
	delete(meta, "rank")
	delete(meta, "alpha")
	want := maps.Clone(parent.Tensors)
	for name := range want {
		switch strings.TrimPrefix(name, adapterPrefix) {
		case site + adapterAlpha:
			delete(want, name)
		case site + adapterAKey, site + adapterDownKey, site + adapterBKey, site + adapterUpKey:
			if name != old.down && name != old.up {
				return id, 0, errors.New("media adapter: ambiguous parent factors")
			}
		}
	}
	want[old.down], want[old.up] = patch.Tensors[next.down], patch.Tensors[next.up]
	for _, name := range slices.Sorted(maps.Keys(want)) {
		t := want[name]
		shard.Tensors = append(shard.Tensors, safetensors.StreamingTensorSpec{Name: name, DType: t.DType, Shape: t.Shape})
	}
	writer, err := safetensors.NewStreamingWriter(destination, safetensors.StreamingPlan{
		Shards: []safetensors.StreamingShardSpec{shard}, Metadata: meta, Binding: a.content + "/" + edit.content + "/" + site,
	})
	if err != nil {
		return id, 0, err
	}
	for _, spec := range shard.Tensors {
		t := want[spec.Name]
		if !writer.Completed(spec.Name) {
			if err := writer.WriteTensor(spec.Name, uint64(t.Size()), t.Reader()); err != nil {
				return id, 0, err
			}
		}
	}
	if err := writer.Finalize(); err != nil {
		return id, 0, err
	}
	loaded, err := readMediaAdapter(filepath.Join(destination, shard.Name))
	if err != nil {
		return id, 0, err
	}
	got, err := loaded.checkedSource()
	if err != nil {
		return id, 0, err
	}
	defer func() { err = errors.Join(err, got.Close()) }()
	if len(got.Tensors) != len(want) || !maps.Equal(meta, got.Metadata[shard.Name]) || loaded.lowRank[site].scale != 1 {
		return id, 0, errors.New("media adapter: changed replacement catalog or scale")
	}
	for name, t := range want {
		v := got.Tensors[name]
		if v.DType != t.DType || !slices.Equal(v.Shape, t.Shape) || v.Size() != t.Size() {
			return id, 0, fmt.Errorf("media adapter: changed type or shape for %s", name)
		}
		expected, actual := sha256.New(), sha256.New()
		n, e1 := io.Copy(expected, t.Reader())
		m, e2 := io.Copy(actual, v.Reader())
		if e1 != nil || e2 != nil || n != t.Size() || m != n || !slices.Equal(expected.Sum(nil), actual.Sum(nil)) {
			return id, 0, errors.Join(e1, e2, fmt.Errorf("media adapter: changed tensor %s", name))
		}
	}
	id, err = artifact.ParseID(loaded.content)
	return id, len(want) - 2, err
}

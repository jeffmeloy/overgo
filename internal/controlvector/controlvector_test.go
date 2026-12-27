package controlvector

import (
	"bytes"
	"encoding/binary"
	"math"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"testing"

	"overgo/internal/roundoff"
	"overgo/internal/testcheck"
)

func TestControlVectorBasisAndGGUF(t *testing.T) {
	t.Parallel()
	// The two protected rows span (1,1,0,0,0) and (0,0,1,0,0).
	p := []float32{1, 1, 1, 0, 0, 1, 1, -1, 0, 0}
	d := []float32{4, 2, 1, 3, 0, 0, 0, 1, 1, 2}
	d0, p0 := slices.Clone(d), slices.Clone(p)
	got := testcheck.Must(Basis(5, d, p))(t)
	if !slices.Equal(d, d0) || !slices.Equal(p, p0) || len(got) != 10 {
		t.Fatal("basis changed its inputs or shape")
	}
	// Allow a float32 rounding of each operand plus the FP64 residual.
	const tolerance = 2 * roundoff.F32Epsilon
	for i, row := range [][]float32{got[:5], got[5:]} {
		if math.Abs(float64(row[0]+row[1])) > tolerance || math.Abs(float64(row[2])) > tolerance {
			t.Fatalf("protected component remains in %v", row)
		}
		for j := range 2 {
			var sum float64
			for k, v := range row {
				sum += float64(v) * float64(got[j*5+k])
			}
			if i == j {
				sum--
			}
			if !(math.Abs(sum) < tolerance) {
				t.Fatalf("rounded Gram residual %d,%d=%v", i, j, sum)
			}
		}
	}
	ordered := testcheck.Must(Basis(3, []float32{0, -3, 0, 2, 0, 0}, nil))(t)
	if !slices.Equal(ordered, []float32{0, -1, 0, 1, 0, 0}) {
		t.Fatalf("order or signs changed: %v", ordered)
	}
	for _, bad := range []struct {
		width int
		d, p  []float32
	}{
		{0, d, p}, {5, d[:4], nil}, {2, []float32{0, 0}, nil},
		{2, []float32{1, 1, 2, 2}, nil}, {2, []float32{1, 0, 1, 1e-8}, nil},
		{5, p[:5], p}, {5, d, append(slices.Clone(p[:5]), p[:5]...)},
		{2, []float32{1, float32(math.Inf(1))}, nil}, {2, []float32{1, float32(math.NaN())}, nil},
	} {
		if _, err := Basis(bad.width, bad.d, bad.p); err == nil {
			t.Fatalf("accepted unstable basis %+v", bad)
		}
	}

	// An independent GGUF v3 record. Signed layer count, no mode hint,
	// one rank-one F32 tensor with deliberately non-unit magnitude.
	var data bytes.Buffer
	put := func(v any) { testcheck.NoError(t, binary.Write(&data, binary.LittleEndian, v)) }
	str := func(s string) { put(uint64(len(s))); data.WriteString(s) }
	data.WriteString("GGUF")
	put(uint32(3))
	put([]uint64{1, 3})
	str("general.architecture")
	put(uint32(8))
	str("controlvector")
	str("controlvector.model_hint")
	put(uint32(8))
	str("fixture")
	str("controlvector.layer_count")
	put(uint32(5))
	put(int32(3))
	str("direction.2")
	put(uint32(1))
	put(uint64(3))
	put(uint32(0))
	put(uint64(0))
	data.Write(make([]byte, (-data.Len())&31))
	put([]float32{2, -4, 0})
	data.Write(make([]byte, (-data.Len())&31))
	dir := t.TempDir()
	path := filepath.Join(dir, "independent.gguf")
	testcheck.NoError(t, os.WriteFile(path, data.Bytes(), 0600))
	want := Map{Model: "fixture", Mode: "add", Layers: 3, Width: 3, Directions: map[int][]float32{2: {2, -4, 0}}}
	if got := testcheck.Must(Load(path, "fixture", 3, 3))(t); !reflect.DeepEqual(got, want) {
		t.Fatalf("independent decode %+v", got)
	}
	for _, wrong := range []struct {
		model         string
		layers, width int
	}{{"other", 3, 3}, {"fixture", 2, 3}, {"fixture", 3, 2}} {
		if _, err := Load(path, wrong.model, wrong.layers, wrong.width); err == nil {
			t.Fatalf("accepted incompatible map %+v", wrong)
		}
	}
	want.Mode = "project-pos"
	want.Directions[1] = []float32{-1, 0, 1}
	saved := filepath.Join(dir, "saved.gguf")
	testcheck.NoError(t, want.Save(saved))
	if got := testcheck.Must(Load(saved, "fixture", 3, 3))(t); !reflect.DeepEqual(got, want) {
		t.Fatalf("round trip %+v", got)
	}
	if err := want.Save(saved); err == nil {
		t.Fatal("overwrote a map")
	}
	for _, row := range [][]float32{{1, 2}, {0, 0, 0}, {1, 2, float32(math.NaN())}, {1, 2, float32(math.Inf(-1))}} {
		want.Directions[1] = row
		if err := want.Save(filepath.Join(dir, "bad.gguf")); err == nil {
			t.Fatalf("wrote invalid vector %v", row)
		}
	}
}

package latentmusic

import (
	"slices"
	"testing"

	"overgo/internal/graphruntime"
	"overgo/internal/media"
	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
	"overgo/internal/testcheck"
)

func TestMusicPeakKeepsStereoBalance(t *testing.T) {
	quiet := []float32{0.25, -0.5}
	trimMusicPeak(quiet)
	if !slices.Equal(quiet, []float32{0.25, -0.5}) {
		t.Fatal("changed a quiet take", quiet)
	}
	loud := []float32{1, -2}
	trimMusicPeak(loud)
	if loud[0] <= 0 || loud[1] != -2*loud[0] || media.StoredPCM16(-loud[1]) >= media.StoredPCM16(1) {
		t.Fatal("channels clipped or changed balance", loud)
	}
}

func TestTurboGraphs(t *testing.T) {
	check := func(g *turboGraph, outputs ...*tensor.Tensor) {
		t.Helper()
		testcheck.NoError(t, g.Err())
		p := testcheck.Must(graphruntime.CompileResidentProgram("Turbo", nil, outputs))(t)
		for _, w := range g.weights {
			if _, ok := p.Graph.InputSlot(w); !ok {
				t.Fatal("unconnected weight", w.Name)
			}
		}
	}
	g := newTurboGraph()
	c := g.condition(make([]float32, 68*1024), make([]float32, 58*1024), make([]float32, 750*64))
	h := g.hints(make([]float32, 150*6))
	check(g, c, h)
	if c.Shape != tensor.MustShape(2048, 127) || h.Shape != tensor.MustShape(64, 750) {
		t.Fatal(c.Shape, h.Shape)
	}
	g = newTurboGraph()
	v := g.velocity(g.input("audio", nil, 384, 375), g.input("context", nil, 2048, 127), g.input("time", nil, 256, 1), 375, 127)
	check(g, v)
	if v.Shape != tensor.MustShape(128, 375) {
		t.Fatal(v.Shape)
	}
}

func TestTurboGridAndDigits(t *testing.T) {
	for i, v := range []float32{1, 21.0 / 22, 0.9, 5.0 / 6, 0.75, 9.0 / 14, 0.5, 0.3, 0} {
		if turboSchedule()[i] != dtype.RoundBF16(v) {
			t.Fatalf("step %d: %g", i, turboSchedule()[i])
		}
	}
	digits := testcheck.Must(codeLevels([]int{2, 3, 5, 6}))(t)
	for i, want := range []float32{-0.4296875, -0.14453125, 0.421875, 0.7109375} {
		if digits[6*i] != want {
			t.Fatalf("digit %d: %g", i, digits[6*i])
		}
	}
	for _, v := range []int{-1, semanticCodes} {
		if _, err := codeLevels([]int{v}); err == nil {
			t.Fatal("invalid semantic index", v)
		}
	}
	levels := testcheck.Must(codeLevels([]int{0, semanticCodes - 1, 8 * 8 * 8}))(t)
	for i := range 6 {
		if levels[i] != -1 || levels[i+6] != 1 {
			t.Fatal("quantizer range", levels)
		}
	}
	if levels[15] != -0.5 || levels[14] != -1 || levels[16] != -1 {
		t.Fatal("wrong digit order", levels)
	}
}

func TestLyricSplitProduct(t *testing.T) {
	for rows, split := range map[uint64]bool{14: false, 20: false, 21: true, 58: true, 64: true, 65: false} {
		if lyricSplitProduct(rows) != split {
			t.Fatal(rows)
		}
	}
}

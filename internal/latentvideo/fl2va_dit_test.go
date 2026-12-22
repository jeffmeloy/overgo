package latentvideo

import (
	"math"
	"testing"

	"overgo/internal/roundoff"
	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
	"overgo/internal/tensor/reference"
	"overgo/internal/testcheck"
)

func TestFL2VADiTSequence(t *testing.T) {
	// 22 source frames span one complete [1,4,4,4,4] group then [1,4].
	// Test every segment boundary, including the right channel restarting
	// the audio clock and the last keyframe using display-frame time.
	freq := make([]float32, 16)
	freq[0] = 1
	p := testcheck.Must(fl2vaSequence(64, 64, 22, 2, []int32{1, 0}, []int{0, 21}, freq))(t)
	if len(p.mod) != 112 || p.audio != 74 || p.video != 28 || p.refs != 8 {
		t.Fatal("wrong FL2VA sequence length")
	}
	at := func(i int, mod uint32, time, y, x float64) {
		t.Helper()
		if p.mod[i] != mod {
			t.Fatalf("row %d has modulation %d, want %d", i, p.mod[i], mod)
		}
		for axis, v := range [...]float64{time, y, x} {
			row := p.rope[i*96+axis*16:]
			// Sequential F32 additions of 5/3 can move the last angle
			// by a few ulps of the elapsed time.
			bound := float64(fl2vaWindow) * roundoff.F32Epsilon * max(1, math.Abs(v))
			if !(math.Abs(float64(row[0])-math.Sin(v)) < bound && math.Abs(float64(row[48])-math.Cos(v)) < bound) {
				t.Fatalf("row %d axis %d has rotation %g,%g, want angle %g", i, axis, row[0], row[48], v)
			}
		}
	}
	at(0, 1, 0, 0, 0)
	at(1, 0, 1, 0, 0)
	at(2, 6, 2, 0, 0)
	at(9, 6, 37, 16, 16)
	at(10, 5, 2, 0, 0)
	at(46, 5, 38, 0, 0)
	at(47, 5, 2, 0, 16)
	at(83, 5, 38, 0, 16)
	at(84, 0, 2, 0, 0)
	at(88, 0, 2+5.0/3, 0, 0)
	at(104, 0, 2+85.0/3, 0, 0)
	at(111, 0, 32, 16, 16)
	plain := testcheck.Must(fl2vaSequence(32, 32, 5, 1, nil, nil, freq))(t)
	if plain.mod[0] != 1 || plain.mod[1] != 5 || plain.mod[17] != 0 {
		t.Fatal("wrong default text or target ordering")
	}
	for _, bad := range [][]int{{1}, {21, 0}, {0, 0}} {
		if _, err := fl2vaSequence(64, 64, 22, 2, nil, bad, freq); err == nil {
			t.Fatalf("accepted keyframe indices %v", bad)
		}
	}
}

func TestFL2VADiTClocks(t *testing.T) {
	// A ramp exposes each interpolated coordinate directly. At sigma_v
	// one half, sigma_a is one fifth and the carrier holds 2.5*x_a.
	d := fl2vaDiT{table: make([]float32, 1025*8)}
	for i := range d.table {
		d.table[i] = float32(i/8) / 1024
	}
	for _, tc := range []struct{ sigma, video, audio, scale, velocity float32 }{{1, 0, 0, 1, 4}, {.5, .5, .8, .4, 1.6}, {.8, .2, .5, .625, 2.5}} {
		times, scale, residual, velocity := d.conditioning(tc.sigma)
		for _, pair := range [][2]float32{{times[0], tc.video}, {times[15], tc.audio}, {times[16], .999}, {scale, tc.scale}, {residual, -3}, {velocity, tc.velocity}} {
			// Two rational clock conversions and the interpolated time row.
			if !(math.Abs(float64(pair[0]-pair[1])) < 8*roundoff.F32Epsilon) {
				t.Fatalf("sigma %g: got %g, want %g", tc.sigma, pair[0], pair[1])
			}
		}
	}
}

func TestFL2VADiTRotaryPairs(t *testing.T) {
	b := tensor.NewBuilder()
	g := fl2vaGraph{b: b, rows: 2}
	g.sin = b.Input("sin", dtype.F32, tensor.MustShape(48, 1, 2))
	g.cos = b.Input("cos", dtype.F32, tensor.MustShape(48, 1, 2))
	x := b.Input("input", dtype.F32, tensor.MustShape(128, 56, 2))
	raw := make([]float32, 128*56*2)
	for i := range raw {
		raw[i] = float32(i + 1)
	}
	s, c := make([]float32, 96), make([]float32, 96)
	for i := range 48 {
		c[i], s[i+48] = 1, 1
	}
	y := g.rotate(x)
	out := testcheck.Must(reference.Execute([]*tensor.Tensor{y}, map[*tensor.Tensor]reference.Value{
		x: {Shape: x.Shape, Data: raw}, g.sin: {Shape: g.sin.Shape, Data: s}, g.cos: {Shape: g.cos.Shape, Data: c},
	}))(t)
	for i, v := range out[y].Data {
		want := raw[i]
		if i >= 128*56 && i%128 < 96 {
			if i%128 < 48 {
				want = -raw[i+48]
			} else {
				want = raw[i-48]
			}
		}
		if v != want {
			t.Fatalf("channel %d: got %g want %g", i, v, want)
		}
	}
}

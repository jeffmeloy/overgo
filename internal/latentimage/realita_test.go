package latentimage

import (
	"image"
	"image/draw"
	"math"
	"slices"
	"testing"

	"overgo/internal/cuda/driver"
	"overgo/internal/graphruntime"
	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
	"overgo/internal/tensor/reference"
	"overgo/internal/testcheck"
)

func TestRealitaChunkPositions(t *testing.T) {
	// 175 frames, 292 stereo ticks. The final two latents use the
	// remaining 8 ticks, after ten five-latent windows.
	d := realitaGrid{width: 4, height: 4, frames: 52, ticks: 292, freq: make([]float32, 16)}
	d.freq[0] = 1
	for i, tick := range []int{29, 57, 85, 114, 142, 170, 199, 227, 255, 284, 292} {
		end, got := RealitaChunkEnd(i, d.frames, d.ticks)
		if end != min(5*(i+1), 52) || got != tick {
			t.Fatalf("chunk %d ends at %d/%d", i, end, got)
		}
	}
	// streaming.py chunk_position_ids. At chunk 9 the sink stays put,
	// the last two full grids shift by 170/3 ticks, and the audio-only
	// prefix follows exactly that shift despite its integer tick start.
	check := func(p h3Layout, row int, clock uint32, time, y, x float32) {
		t.Helper()
		if p.mod[row] != clock {
			t.Fatalf("row %d clock %d", row, p.mod[row])
		}
		for i, pos := range []float32{time, y, x} {
			s, c := math.Sincos(float64(pos))
			j := row*96 + i*16
			if p.rope[j] != float32(s) || p.rope[j+48] != float32(c) {
				t.Fatalf("row %d axis %d does not rotate at %v", row, i, pos)
			}
		}
	}
	sink := d.media(0, 9, false)
	check(sink, 0, 0, 30000, 0, 0)
	check(sink, 4, 0, 30000+5.0/3, 0, 0)
	check(sink, 19, 0, 30000+65.0/3, 16, 16)
	check(sink, 20, 5, 30000, 0, 0)
	check(sink, 77, 5, 30028, 0, 16)
	earlier := d.media(3, 9, true)
	check(earlier, 0, 5, 30085-170.0/3, 0, 0)
	check(earlier, 57, 5, 30113-170.0/3, 0, 16)
	check(d.media(8, 9, false), 0, 0, 30170, 0, 0)
	now := d.media(9, 9, false)
	check(now, 0, 0, 30000+595.0/3, 0, 0)
	check(now, 20, 5, 30255-170.0/3, 0, 0)
	if tail := d.media(10, 10, false); tail.target != 8 || len(tail.mod) != 24 {
		t.Fatalf("tail %d of %d", tail.target, len(tail.mod))
	}
}

func TestRealitaGraphs(t *testing.T) {
	d := realitaGrid{width: 4, height: 4, frames: 52, ticks: 292, freq: make([]float32, 16)}
	d.freq[0] = 1
	r := H3AVRequest{Width: 4, Height: 4, Frames: 52, Ticks: 292, Tags: []int32{1, 0}, Hidden: make([]float32, 2*h3TextWidth), Pictures: []H3AVReference{{Width: 4, Height: 4, Latent: make([]float32, 24*16)}}}
	blocks := testcheck.Must(realitaConditions(r, make([]float32, h3TextWidth), []int32{1}, d.freq))(t)
	if !slices.Equal(blocks[0].mod, []uint32{1, 0}) || blocks[1].rope[0] != float32(math.Sin(2)) || blocks[2].rope[0] != float32(math.Sin(20480)) {
		t.Fatal("wrong global, reference or motion rows")
	}
	var prefix []int
	check := func(p h3Layout, persist bool) {
		t.Helper()
		g := testcheck.Must(compileRealita(p, slices.Clone(prefix), persist))(t)
		a := g.stream
		testcheck.Must(graphruntime.CompileResidentProgram("Realita", a.inputs, a.outputs))(t)
		want := h3Layers
		if persist {
			want-- // Final attention does not feed cached KV.
			if len(a.outputs) != 2*h3Layers {
				t.Fatal("missing KV outputs")
			}
			for _, out := range a.outputs {
				if out.Type != dtype.BF16 || out.Op != tensor.OpCacheStore || !out.Shape.Equal(tensor.MustShape(h3Inner, uint64(len(p.mod)))) {
					t.Fatal("wrong cache type or extent")
				}
			}
		} else if len(a.outputs) != 1 || !g.output.Shape.Equal(tensor.MustShape(96, uint64(p.target))) {
			t.Fatal("velocity must return only the video")
		}
		if len(a.inputs) != want*2*len(prefix) {
			t.Fatalf("missing prefix inputs %d", len(a.inputs))
		}
		count := 0
		for _, node := range testcheck.Must(tensor.Topological(a.outputs...))(t) {
			if attn, ok := node.Attrs.(tensor.AttentionAttributes); ok {
				count++
				if attn.Causal || attn.Int8 || node.Inputs[0].Shape.Dims[2] != g.sequence || node.Inputs[1].Shape.Dims[2] != g.rope.Shape.Dims[2] {
					t.Fatal("expected full BF16 attention over prefix plus current KV")
				}
			}
		}
		if count != want {
			t.Fatalf("got %d attentions, want %d", count, want)
		}
	}
	for _, p := range blocks {
		check(p, true)
		prefix = append(prefix, len(p.mod))
	}
	prefix = append(prefix, 78, 58, 56, 56, 58, 56, 76)
	check(d.media(9, 9, false), false)
	prefix = slices.Delete(prefix, 2, 3)
	check(d.media(9, 9, false), true)
}

// A synthetic key is first saved unrotated, then rotated against a new
// position alongside a fresh row. The query reads the final position only.
func TestRealitaCachedRotation(t *testing.T) {
	g := newH3Graph(1, dtype.F32)
	b := g.b
	a := &realitaAttention{persist: true, prefix: []int{1}, rows: []uint32{0}}
	g.stream = a
	g.sine = b.Input("sine", dtype.F32, tensor.MustShape(48, 1, 2))
	g.cosine = b.Input("cosine", dtype.F32, g.sine.Shape)
	key := b.Input("key", dtype.F32, tensor.MustShape(h3HeadWidth, h3Heads, 1))
	value := b.Input("value", dtype.F32, key.Shape)
	k, v := a.join(g, "", key, value)
	q, rotated := g.rotateHead(key), g.rotateHead(k)
	testcheck.NoError(t, b.Err())
	feeds := map[*tensor.Tensor]reference.Value{}
	for i, node := range []*tensor.Tensor{key, value, a.inputs[0], a.inputs[1]} {
		data := make([]float32, h3Inner)
		data[0], data[48], data[127] = float32(i+1), float32(i+5), float32(i+9)
		feeds[node] = reference.Value{Shape: node.Shape, Data: data}
	}
	sin, cos := make([]float32, 96), make([]float32, 96)
	sin[0], cos[48] = 1, -1
	feeds[g.sine] = reference.Value{Shape: g.sine.Shape, Data: sin}
	feeds[g.cosine] = reference.Value{Shape: g.cosine.Shape, Data: cos}
	// ExecuteOperation handles BF16 cache storage in a materialized F32
	// reference value, while the whole-program reference requires F32.
	for _, node := range testcheck.Must(tensor.Topological(q, rotated, v, a.outputs[0], a.outputs[1]))(t) {
		if node.Op == tensor.OpInput {
			continue
		}
		var in []reference.Value
		for _, operand := range node.Inputs {
			in = append(in, feeds[operand])
		}
		feeds[node] = testcheck.Must(reference.ExecuteOperation(node, in))(t)
	}
	if z := feeds[rotated].Data; z[0] != -7 || z[48] != 3 || z[127] != 11 || z[h3Inner] != -1 || z[h3Inner+48] != -5 || !slices.Equal(z[h3Inner:], feeds[q].Data) {
		t.Fatal("rolling rotation or query suffix differs")
	}
	if feeds[v].Data[0] != 4 || feeds[v].Data[h3Inner] != 2 || feeds[a.outputs[0]].Data[0] != 1 || feeds[a.outputs[1]].Data[0] != 2 {
		t.Fatal("cache did not preserve current unrotated KV")
	}
}

func TestRealitaHistory(t *testing.T) {
	d := Realita{realitaGrid: realitaGrid{frames: 502}, fixed: []realitaKV{{chunk: -3}, {chunk: -2}, {chunk: -1}}}
	last := d.frames / h3RunLatents
	for i := range last + 1 {
		if i == last {
			// The final chunk drops history without executing a clean graph.
			testcheck.NoError(t, d.commit(t.Context(), []float32{1}, nil))
			if len(d.history) != 0 {
				t.Fatal("history retained at end of draw")
			}
			break
		}
		testcheck.NoError(t, d.advance(realitaKV{chunk: i}))
		for _, clean := range []bool{false, true} {
			want := []int{-3, -2}
			if !clean {
				want = append(want, -1)
			}
			want = append(want, 0)
			for j := max(1, i-5); j <= i; j++ {
				want = append(want, j)
			}
			var got []int
			for _, e := range d.prefix(clean) {
				got = append(got, e.chunk)
			}
			if !slices.Equal(got, want) {
				t.Fatalf("after %d, clean %t, prefix %v, want %v", i, clean, got, want)
			}
		}
	}
	// Detaching two stereo tails must copy each block's BF16 audio
	// suffix and leave no retained view into its video allocation.
	e := realitaKV{rows: 76, audio: 56, ptrs: []driver.DevicePtr{1, 1 << 24}}
	copy := e.audioCopy()
	const stride = 56 * 128 * 2
	if copy.Storage != dtype.BF16 || !copy.Shape.Equal(tensor.MustShape(7168, 56, 2)) || len(copy.Segments) != 2 {
		t.Fatal("wrong stereo tail storage")
	}
	for i, part := range copy.Segments {
		if part.Source != e.ptrs[i]+20*stride || part.Bytes != 56*stride {
			t.Fatalf("tail %d copied %+v", i, part)
		}
	}
}

// scheduler.py shift_sigma and RenoiseScheduler.step with a fixed
// two-element velocity and noise at every step, rounded in F32.
func TestRealitaRenoise(t *testing.T) {
	x := []float32{.32, -.31}
	want := [][2]float32{{.29168752, -1.14312506}, {.27772918, -1.14208329}, {.25196093, -1.05015624}, {.17508593, -.75640625}}
	for i, pair := range want {
		realitaStep(x, []float32{.123, -.47}, []float32{.298, -1.23}, realitaSigmas[i], realitaSigmas[i+1])
		if [2]float32(x) != pair {
			t.Fatalf("step %d = %v, want %v", i, x, pair)
		}
	}
}

func TestRealitaPreparedPortrait(t *testing.T) {
	// The fixture's 512x640 aspect on the test canvas leaves 13 black
	// columns, six on the left. An extreme crop gets black bars before
	// rounding to the 32 grid, even when no downscaling is needed.
	for _, tc := range []struct {
		size, canvas image.Point
		lit          image.Rectangle
	}{
		{image.Pt(512, 640), image.Pt(320, 384), image.Rect(6, 0, 313, 384)},
		{image.Pt(256, 16), image.Pt(256, 64), image.Rect(0, 24, 256, 40)},
	} {
		pic := image.NewRGBA(image.Rectangle{Max: tc.size})
		draw.Draw(pic, pic.Bounds(), image.White, image.Point{}, draw.Src)
		got := testcheck.Must(realitaPortrait(pic, 320, 384))(t)
		if got.Bounds().Size() != tc.canvas {
			t.Fatalf("got %v want %v", got.Bounds(), tc.canvas)
		}
		for y := range tc.canvas.Y {
			for x := range tc.canvas.X {
				v, _, _, _ := got.At(x, y).RGBA()
				if (v != 0) != image.Pt(x, y).In(tc.lit) {
					t.Fatalf("bad padding at %d,%d", x, y)
				}
			}
		}
	}
}

package latentimage

import (
	"math"
	"slices"
	"strings"
	"testing"

	"overgo/internal/roundoff"
	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
	"overgo/internal/tensor/reference"
	"overgo/internal/testcheck"
	"overgo/internal/torchrng"
)

func TestH3DiTLayout(t *testing.T) {
	freq := make([]float32, 16)
	freq[0] = 1
	z := make([]float32, 192)
	for i := range z {
		z[i] = float32(i)
	}
	r := h3Reference{z, 64, 32}
	p := testcheck.Must(packH3Layout([]int32{1, 0}, []h3Reference{r, r}, 64, 64, 17, freq))(t)
	if !slices.Equal(p.mod, []uint32{1, 0, 3, 3, 3, 3, 0, 0, 0, 0}) || !slices.Equal(p.refs[:192], p.refs[192:]) {
		t.Fatal("wrong modality rows or reference RNG stream")
	}
	noise := testcheck.Must(torchrng.CPUNormal(17, 192))(t)
	for i, j := range []int{0, 1, 4, 5, 8, 9, 12, 13} {
		if p.refs[i] != 0.999*z[j]+0.001*noise[i] {
			t.Fatalf("wrong reference channel or noise at %d", i)
		}
	}
	for row, coords := range map[int][3]float32{1: {1, 0, 0}, 2: {2, 16 * (1 - 1/math.Sqrt2), 16 * (1 - math.Sqrt2)}, 4: {3, 16 * (1 - 1/math.Sqrt2), 16 * (1 - math.Sqrt2)}, 9: {4, 16, 16}} {
		for axis, v := range coords {
			j := row*96 + axis*16
			if p.rope[j] != float32(math.Sin(float64(v))) || p.rope[j+48] != float32(math.Cos(float64(v))) {
				t.Fatalf("row %d axis %d", row, axis)
			}
		}
	}
}

func TestH3DiTTimeAndHeadBank(t *testing.T) {
	s := h3Schedule{Grid: []float32{1, 0.9675236940383911, 0.8875485062599182, 0.75, 0.5327739119529724, 0.23200887441635132, 0}, table: make([]float32, 1025*8)}
	for i := range s.table {
		s.table[i] = float32(i/8) / 1024
	}
	sigmas := s.sigmas()
	if len(sigmas) != 21 || sigmas[0] != 1 || sigmas[10] != 0.75 || sigmas[20] != 0 {
		t.Fatalf("schedule %v", sigmas)
	}
	for i := range 20 {
		pos := float64(i) * 6 / 20
		lo := int(pos)
		want := float64(s.Grid[lo]) + (pos-float64(lo))*float64(s.Grid[lo+1]-s.Grid[lo])
		if math.Abs(float64(sigmas[i])-want) > roundoff.F32Epsilon {
			t.Fatalf("sigma %d = %g, want %g", i, sigmas[i], want)
		}
	}
	embed, w := s.conditioning(sigmas[10], sigmas[11], true)
	if embed[0] != 0.25 || embed[8] != 0.999 || !slices.Equal(w, []float32{1, 0, 0, 1, 0, 0}) {
		t.Fatalf("time %v, heads %v", embed, w)
	}
	g := newH3Graph(1, dtype.F32)
	g.heads = g.b.Input("heads", dtype.F32, tensor.MustShape(6))
	bank := g.b.Input("bias", dtype.F32, tensor.MustShape(12))
	y := g.blend(bank, 2)
	testcheck.NoError(t, g.b.Err())
	values := testcheck.Must(reference.Execute([]*tensor.Tensor{y}, map[*tensor.Tensor]reference.Value{
		g.heads: {Shape: g.heads.Shape, Data: w}, bank: {Shape: bank.Shape, Data: []float32{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}},
	}))(t)
	if !slices.Equal(values[y].Data, []float32{8, 10}) {
		t.Fatalf("base plus offset %v", values[y].Data)
	}
}

func TestH3DiTPartialRotation(t *testing.T) {
	g := newH3Graph(1, dtype.F32)
	g.sine = g.b.Input("sine", dtype.F32, tensor.MustShape(48, 1, 1))
	g.cosine = g.b.Input("cosine", dtype.F32, g.sine.Shape)
	x := g.b.Input("head", dtype.F32, tensor.MustShape(128, 2, 1))
	y := g.rotateHead(x)
	testcheck.NoError(t, g.b.Err())
	sine := make([]float32, 48)
	for i := range sine {
		sine[i] = 1
	}
	data := make([]float32, 256)
	for i := range data {
		data[i] = float32(i)
	}
	values := testcheck.Must(reference.Execute([]*tensor.Tensor{y}, map[*tensor.Tensor]reference.Value{
		x:        {Shape: x.Shape, Data: data},
		g.sine:   {Shape: g.sine.Shape, Data: sine},
		g.cosine: {Shape: g.cosine.Shape, Data: make([]float32, 48)},
	}))(t)
	for i, v := range values[y].Data {
		want := data[i]
		switch {
		case i%128 < 48:
			want = -data[i+48]
		case i%128 < 96:
			want = data[i-48]
		}
		if v != want {
			t.Fatalf("rotated channel %d = %g, want %g", i, v, want)
		}
	}
}

// A shot in which nobody speaks sends no sound, and one drawn from its words alone sends no picture either.
func TestH3AVPlacesTheReferencesAShotHas(t *testing.T) {
	t.Parallel()
	const side, tokens = 2 * h3Patch, 3
	picture := H3AVReference{Latent: make([]float32, h3Channels*side*side), Width: side, Height: side}
	sound := make([]float32, h3AudioChannels*h3AudioStreams)
	for name, shot := range map[string]H3AVRequest{
		"words":              {},
		"a picture":          {Pictures: []H3AVReference{picture}},
		"a sound":            {Sounds: [][]float32{sound}},
		"a picture, a sound": {Pictures: []H3AVReference{picture}, Sounds: [][]float32{sound}},
		"a held frame":       {Held: 1},
	} {
		shot.Hidden, shot.Tags = make([]float32, tokens*h3TextWidth), []int32{1, 1, 1}
		shot.Width, shot.Height, shot.Frames, shot.Ticks = side, side, 1+shot.Held, 1
		layout := testcheck.Must(packH3AV(shot, make([]float32, 16)))(t)
		graph := testcheck.Must(compileH3AV(layout, false))(t)
		if (graph.refs != nil) != (shot.Pictures != nil) || (graph.sounds != nil) != (shot.Sounds != nil) {
			t.Errorf("%s: the graph takes pictures %v and sounds %v", name, graph.refs != nil, graph.sounds != nil)
		}
		if video, audio := graph.output.Shape.RowCount(), graph.audioOut.Shape.RowCount(); video != uint64(layout.video) || audio != uint64(layout.audio) {
			t.Errorf("%s: draws %d rows of video and %d of audio, want %d and %d", name, video, audio, layout.video, layout.audio)
		}
		// The clip's rows come last, a frame it is given on the pinned pictures' clock and one it draws on its own.
		if clip := layout.mod[len(layout.mod)-layout.video:]; clip[0] != uint32(h3PictureClock*3*shot.Held) || clip[len(clip)-1] != h3VideoClock*3 {
			t.Errorf("%s: the clip's rows take the modulations %v", name, clip)
		}
		// Every block of both forms attends in comfy_kitchen's int8, as v14's attention node sets the transformer, and
		// only the routed form's routes. A block's second feed-forward projection reads the activated product unrounded
		// (gated): a whole draw cannot tell the rounded one apart.
		for _, form := range []*h3Graph{graph, testcheck.Must(compileH3AV(layout, true))(t)} {
			routed, attended, fed := form != graph, 0, 0
			for _, node := range testcheck.Must(tensor.Topological(form.output, form.audioOut))(t) {
				attention, is := node.Attrs.(tensor.AttentionAttributes)
				if is && (!attention.Int8 || (attention.Routed != tensor.RoutedAttention{}) != routed) {
					t.Fatalf("%s, routed %v: a block attends %+v", name, routed, attention)
				}
				if is {
					attended++
				}
				if node.Op == tensor.OpMulMat && strings.HasSuffix(node.Inputs[0].Name, ".mlp.fc2.weight") {
					if fed++; node.Inputs[1].Op != tensor.OpMultiply {
						t.Fatalf("%s, routed %v: %s reads %v, not the activated product", name, routed, node.Inputs[0].Name, node.Inputs[1].Op)
					}
				}
			}
			if attended == 0 || fed == 0 {
				t.Fatalf("%s, routed %v: the form attends %d times and feeds %d", name, routed, attended, fed)
			}
		}
	}
}

func TestH3ContinuationClocksBothStereoRows(t *testing.T) {
	t.Parallel()
	const ticks = 65
	tail := H3AVTail{Context: 22, Frames: 12, Video: make([]float32, h3Channels*12*h3Patch*h3Patch), Audio: make([]float32, h3AudioChannels*h3AudioStreams*ticks)}
	r := H3AVRequest{Hidden: make([]float32, h3TextWidth), Tags: []int32{1}, Width: h3Patch, Height: h3Patch, Frames: 12, Ticks: ticks, Held: 7, Guide: &tail}
	layout := testcheck.Must(packH3AV(r, make([]float32, 16)))(t)
	end := len(layout.mod) - layout.video
	for i, mod := range layout.mod[end-layout.audio : end] {
		clock := h3AudioClock
		if i%ticks < 37 {
			clock = h3SoundClock
		}
		if mod != uint32(clock*3+h3AudioModality) {
			t.Fatalf("modulation at row %d is %d", i, mod)
		}
	}
}

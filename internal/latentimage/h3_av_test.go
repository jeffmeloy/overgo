package latentimage

import (
	"math"
	"slices"
	"testing"

	"overgo/internal/testcheck"
	"overgo/internal/torchrng"
)

// ComfyUI 892d255e7 PackedLayout. A longer picture stream, a longer soundtrack and a silent
// video advance the shared origin by 25/3, 3 and 110/3 ticks. The guide starts there too.
func TestH3AVVideoReferenceOrder(t *testing.T) {
	t.Parallel()
	values := func(n, start int) []float32 {
		v := make([]float32, n)
		for i := range v {
			v[i] = float32(start + i)
		}
		return v
	}
	r := H3AVRequest{
		Hidden: make([]float32, h3TextWidth), Tags: []int32{1}, Width: 2, Height: 2, Frames: 3, Ticks: 2, Held: 1,
		Guide:    &H3AVTail{Context: 5, Frames: 2, Video: make([]float32, 192), Audio: make([]float32, 512)},
		Pictures: []H3AVReference{{values(96, 1), 2, 2}, {values(96, 2), 2, 2}},
		Sounds:   [][]float32{values(64, 3), values(128, 4)},
		Videos: []H3AVVideoReference{
			{Latent: values(768, 5), Audio: values(64, 6), Width: 4, Height: 4, Frames: 2},
			{Latent: values(96, 7), Audio: values(192, 8), Width: 2, Height: 2, Frames: 1},
			{Latent: values(672, 9), Width: 2, Height: 2, Frames: 7},
		},
	}
	freq := [16]float32{1}
	p := testcheck.Must(packH3AV(r, freq[:]))(t)
	g := testcheck.Must(compileH3AV(p, false))(t)
	if g.refs.Shape.RowCount() != 20 || g.sounds.Shape.RowCount() != 30 || g.output.Shape.RowCount() != 3 || g.audioOut.Shape.RowCount() != 4 {
		t.Fatal("wrong reference or target extents")
	}
	var mods []uint32
	var rope []float32
	row := func(mod uint32, time, y, x float32) {
		mods = append(mods, mod)
		rope = AppendH3Position(rope, &freq, time, y, x)
	}
	row(1, 0, 0, 0)
	row(6, 54, 0, 0)
	row(6, 54+5.0/3, 0, 0)
	for i := range 16 {
		row(11, float32(54+i%8), 0, 0)
	}
	row(6, 1, 0, 0)
	row(6, 2, 0, 0)
	// The stereo edges belong to the reference's four-patch grid.
	row(11, 3, 0, 0)
	row(11, 3, 0, 16)
	for _, tick := range []float32{3, 3 + 5.0/3} {
		for i := range 4 {
			row(6, tick, float32(i/2*16), float32(i%2*16))
		}
	}
	for i := range 6 {
		row(11, float32(34.0/3+float64(i%3)), 0, 0)
	}
	row(6, 34.0/3, 0, 0)
	for _, frame := range []int{0, 1, 5, 9, 13, 17, 18} {
		row(6, float32(43+5*frame)/3, 0, 0)
	}
	for _, tick := range []float32{51, 51, 52, 53, 52, 53} {
		row(11, tick, 0, 0)
	}
	for _, tick := range []float32{54, 55, 54, 55} {
		row(5, tick, 0, 0)
	}
	row(6, 54, 0, 0)
	row(0, 54+5.0/3, 0, 0)
	row(0, 54+25.0/3, 0, 0)
	if !slices.Equal(p.mod, mods) || !slices.Equal(p.rope, rope) {
		t.Fatal("packed clocks or positions differ from PackedLayout")
	}
	next, pos := map[bool]int{}, 1
	for _, run := range p.runs() {
		for i := range run.rows {
			audio := mods[pos]%3 == 2
			if run.audio != audio || run.start+i != next[audio] {
				t.Fatalf("row %d reads the wrong stream or offset in %+v", pos, run)
			}
			next[audio]++
			pos++
		}
	}
	if pos != len(mods) {
		t.Fatalf("packed %d of %d rows", pos, len(mods))
	}
	for i, want := range map[int]float32{16: 6, 18: 8, 23: 13, 24: 3, 26: 4, 29: 7} {
		if got := p.sounds[i*32]; got != want {
			t.Fatalf("sound row %d starts at %g, want %g", i, got, want)
		}
	}
	// Each visual restarts its draw once after patchification, across all its frames.
	noise := testcheck.Must(torchrng.CPUNormal(r.Seed, 768))(t)
	for i, sample := range map[int][2]int{2: {1, 0}, 3: {2, 0}, 4: {5, 0}, 5: {7, 1}, 8: {21, 4}, 12: {7, 0}, 13: {9, 0}, 19: {33, 6}} {
		want := h3Augment*float32(sample[0]) + (1-h3Augment)*noise[sample[1]*96]
		if got := p.refs[i*96]; got != want {
			t.Fatalf("visual row %d starts at %g, want %g", i, got, want)
		}
	}
}

// ComfyUI 892d255e7 PackedLayout sees RefMod's video and audio as consecutive blocks.
// Seven latent frames cover 22 pixel frames, so the sound starts 110/3 ticks later.
func TestH3AVLocationReference(t *testing.T) {
	t.Parallel()
	r := H3AVRequest{
		Hidden: make([]float32, h3TextWidth), Tags: []int32{1}, Width: 4, Height: 4, Frames: 3, Ticks: 1,
		Guide:    &H3AVTail{Context: 5, Frames: 2, Video: make([]float32, 768), Audio: make([]float32, 512)},
		Pictures: []H3AVReference{{make([]float32, 96), 2, 2}},
		Videos:   []H3AVVideoReference{{Latent: make([]float32, 96), Audio: make([]float32, 128), Width: 2, Height: 2, Frames: 1}},
		Sounds:   [][]float32{make([]float32, 64)},
		Location: &H3AVVideoReference{Latent: make([]float32, 672), Audio: make([]float32, 128), Width: 2, Height: 2, Frames: 7},
	}
	r.Location.Latent[24], r.Location.Audio[3] = 9, 7
	freq := [16]float32{1}
	p := testcheck.Must(packH3AV(r, freq[:]))(t)
	check := func(i int, mod uint32, tick float64, x float32) {
		t.Helper()
		if p.mod[i] != mod || !slices.Equal(p.rope[i*96:(i+1)*96], AppendH3Position(nil, &freq, float32(tick), 0, x)) {
			t.Fatalf("row %d: want modulation %d at tick %g, x %g", i, mod, tick, x)
		}
	}
	// Text, guide (8 visual and 16 stereo rows), picture, paired sound and video, then sound.
	check(25, 6, 1, 0)
	check(26, 11, 2, 0)
	check(30, 6, 2, 0)
	check(31, 11, 4, 0)
	for i, frame := range []int{0, 1, 5, 9, 13, 17, 18} {
		check(33+i, 6, 5+float64(5*frame)/3, 0)
	}
	noise := testcheck.Must(torchrng.CPUNormal(r.Seed, len(r.Location.Latent)))(t)
	want := h3Augment*float32(9) + (1-h3Augment)*noise[6*h3Features]
	if got := p.refs[len(p.refs)-h3Features]; got != want {
		t.Fatalf("last location frame starts at %g, want %g", got, want)
	}
	// Standalone stereo uses the target's width, even though the location video has only one patch.
	for i := range 4 {
		check(40+i, 11, 5+110.0/3+float64(i%2), float32(i/2*16))
	}
	if got := p.sounds[len(p.sounds)-h3AudioChannels]; got != 7 {
		t.Fatalf("last right channel tick starts at %g, want 7", got)
	}
	const origin = 5 + 110.0/3 + 2
	check(1, 6, origin, 0)
	check(9, 11, origin, 0)
	check(44, 5, origin, 0)
	check(46, 0, origin, 0)
}

func TestH3AVRejectsInvalidVideoReferences(t *testing.T) {
	t.Parallel()
	v := H3AVVideoReference{Latent: make([]float32, 192), Audio: make([]float32, 64), Width: 2, Height: 2, Frames: 2}
	r := H3AVRequest{Hidden: make([]float32, h3TextWidth), Tags: []int32{1}, Width: 2, Height: 2, Frames: 1, Ticks: 1}
	for name, change := range map[string]func(*H3AVVideoReference){
		"no frames":            func(v *H3AVVideoReference) { v.Frames = 0 },
		"odd per-frame height": func(v *H3AVVideoReference) { v.Height, v.Width = 1, 4 },
		"odd width":            func(v *H3AVVideoReference) { v.Height, v.Width = 4, 1 },
		"frame overflow":       func(v *H3AVVideoReference) { v.Frames = math.MaxInt },
		"area overflow":        func(v *H3AVVideoReference) { v.Width, v.Height = math.MaxInt-1, math.MaxInt-1 },
		"missing latent":       func(v *H3AVVideoReference) { v.Latent = nil },
		"short latent":         func(v *H3AVVideoReference) { v.Latent = v.Latent[:191] },
		"nonfinite latent":     func(v *H3AVVideoReference) { v.Latent = slices.Clone(v.Latent); v.Latent[191] = float32(math.NaN()) },
		"empty audio":          func(v *H3AVVideoReference) { v.Audio = []float32{} },
		"partial tick":         func(v *H3AVVideoReference) { v.Audio = make([]float32, 65) },
		"nonfinite audio":      func(v *H3AVVideoReference) { v.Audio = make([]float32, 64); v.Audio[63] = float32(math.Inf(1)) },
	} {
		bad := v
		change(&bad)
		r.Videos, r.Location = []H3AVVideoReference{v, bad}, nil
		if _, err := packH3AV(r, make([]float32, 16)); err == nil {
			t.Errorf("accepted %s", name)
		}
		r.Videos, r.Location = nil, &bad
		if _, err := packH3AV(r, make([]float32, 16)); err == nil {
			t.Errorf("accepted location with %s", name)
		}
	}
	silent := v
	silent.Audio = nil
	r.Location = &silent
	if _, err := packH3AV(r, make([]float32, 16)); err == nil {
		t.Error("accepted a location without audio")
	}
	// Leave room for two video rows and just one of the paired stereo rows.
	r.Frames = math.MaxUint32/(2*h3Feed) - 1 - 2 - 3
	r.Videos, r.Location = []H3AVVideoReference{v}, nil
	if _, err := packH3AV(r, make([]float32, 16)); err == nil {
		t.Error("accepted a paired soundtrack past the packed row limit")
	}
}

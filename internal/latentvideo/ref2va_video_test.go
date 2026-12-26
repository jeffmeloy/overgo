package latentvideo

import (
	"context"
	"errors"
	"image"
	"path/filepath"
	"slices"
	"testing"

	"overgo/internal/latentimage"
	"overgo/internal/media"
	"overgo/internal/safetensors"
	"overgo/internal/testcheck"
)

func TestRef2VAReferenceSampling(t *testing.T) {
	for in, want := range map[image.Point]image.Point{
		image.Pt(720, 576): image.Pt(704, 576), image.Pt(1920, 1080): image.Pt(1344, 768), image.Pt(896, 896): image.Pt(768, 768),
	} {
		if got := ref2vaVideoCanvas(in); got != want {
			t.Fatalf("canvas %v became %v, want %v", in, got, want)
		}
	}
	v := Ref2VAReferenceClip{Frames: make([]image.Image, 56), Sound: &media.DecodedAudio{}}
	for i := range v.Frames {
		v.Frames[i] = image.NewGray(image.Rect(0, 0, 64, 64))
	}
	f, q, err := v.prepare(t.Context(), 38)
	testcheck.NoError(t, err)
	if len(f) != 22 || !q.Audio || !slices.Equal(q.Frames, []image.Image{v.Frames[0], v.Frames[12]}) {
		t.Fatal("video exceeded target, missed audio or sampled outside the 2 fps grid")
	}
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	if _, _, err := v.prepare(ctx, 56); !errors.Is(err, context.Canceled) {
		t.Fatalf("cancel: %v", err)
	}
	v.Frames[4] = nil
	for _, n := range []int{4, 5} {
		if _, _, err := v.prepare(t.Context(), n); err == nil {
			t.Fatal("accepted incomplete reference")
		}
	}
}

func TestRef2VAPairedTracks(t *testing.T) {
	canvas := image.Pt(128, 128)
	clip := latentimage.H3AVVideoReference{Latent: make([]float32, 24*2*4*4), Width: 4, Height: 4, Frames: 2}
	second := clip
	second.Audio = make([]float32, 32*2*7)
	second.Audio[1] = 5
	p := ref2vaPack{conditions: map[image.Point]*ref2vaCondition{canvas: {ref2vaText: ref2vaText{tokens: []int32{1}, tags: []int32{1}, hidden: []float32{9}}}}, videos: []latentimage.H3AVVideoReference{clip, second}}
	path := filepath.Join(t.TempDir(), "pair.safetensors")
	testcheck.NoError(t, p.write(path, canvas))
	var r latentimage.H3AVRequest
	testcheck.NoError(t, readRef2VACondition(path, &r))
	if len(r.Videos) != 2 || r.Videos[0].Audio != nil || !slices.Equal(r.Videos[1].Audio, second.Audio) || len(r.Sounds) != 0 {
		t.Fatal("shifted a paired voice to the wrong slot")
	}
	p.videos = nil
	p.location = &latentimage.H3AVVideoReference{Frames: 7, Height: 22, Width: 40, Latent: make([]float32, 24*7*22*40), Audio: second.Audio}
	p.location.Latent[2] = 3
	opening := filepath.Join(t.TempDir(), "return.safetensors")
	testcheck.NoError(t, p.write(opening, canvas))
	var returned latentimage.H3AVRequest
	testcheck.NoError(t, readRef2VACondition(opening, &returned))
	if returned.Location == nil || !slices.Equal(returned.Location.Latent, p.location.Latent) || !slices.Equal(returned.Location.Audio, second.Audio) || len(returned.Videos)+len(returned.Sounds) != 0 {
		t.Fatal("the sampler lost a location track or assigned a prompt slot")
	}
	bad := filepath.Join(t.TempDir(), "orphan.safetensors")
	testcheck.NoError(t, safetensors.Save(bad, map[string][]float32{"conditioning": {9}, "tags": {1}, "video.2.audio": second.Audio}, map[string][]int{"conditioning": {1, 1, 1}, "tags": {1}, "video.2.audio": {32, 2, 7}}, nil))
	if err := readRef2VACondition(bad, &latentimage.H3AVRequest{}); err == nil {
		t.Fatal("accepted an orphan soundtrack")
	}
}

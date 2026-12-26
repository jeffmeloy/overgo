package latentvideo

import (
	"context"
	"errors"
	"math"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"overgo/internal/latentimage"
	"overgo/internal/safetensors"
	"overgo/internal/testcheck"
)

func TestRef2VAVideoInput(t *testing.T) {
	path := filepath.Join(t.TempDir(), "missing")
	v := SourceVideo{Channels: 3, Frames: 5, Height: 32, Width: 32, Pixels: make([]float32, 3*5*32*32)}
	ctx, cancel := context.WithCancelCause(t.Context())
	stop := errors.New("cancelled source")
	cancel(stop)
	if _, _, err := EncodeRef2VAVideo(ctx, path, v); !errors.Is(err, stop) {
		t.Fatalf("cancellation returned %v", err)
	}
	for name, change := range map[string]func(*SourceVideo){
		"still":      func(v *SourceVideo) { v.Frames = 1; v.Pixels = v.Pixels[:3*32*32] },
		"alpha":      func(v *SourceVideo) { v.Channels = 4 },
		"extent":     func(v *SourceVideo) { v.Width = 16; v.Pixels = v.Pixels[:len(v.Pixels)/2] },
		"incomplete": func(v *SourceVideo) { v.Pixels = v.Pixels[1:] },
		"nonfinite":  func(v *SourceVideo) { v.Pixels[0] = float32(math.NaN()) },
		"signed":     func(v *SourceVideo) { v.Pixels[0] = -1 },
	} {
		bad := v
		bad.Pixels = slices.Clone(v.Pixels)
		change(&bad)
		if _, _, err := EncodeRef2VAVideo(t.Context(), path, bad); err == nil || errors.Is(err, os.ErrNotExist) {
			t.Fatalf("%s reached the weights: %v", name, err)
		}
	}
	if _, _, err := EncodeRef2VAVideo(t.Context(), path, v); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("valid clip lost the missing weights error: %v", err)
	}
}

func TestRef2VAStartingClip(t *testing.T) {
	r := latentimage.H3AVRequest{Width: 2, Height: 2, Frames: 2, Ticks: 8}
	s := Ref2VASample{Width: 32, Height: 32, Frames: 5, Start: filepath.Join(t.TempDir(), "start")}
	video, audio := make([]float32, 24*2*2*2), make([]float32, 32*2*8)
	video[0], video[len(video)-1] = 1, 2
	audio[0], audio[len(audio)-1] = 3, 4
	testcheck.NoError(t, safetensors.Save(s.Start, map[string][]float32{"video": video, "audio": audio}, map[string][]int{"video": {1, 24, 2, 2, 2}, "audio": {1, 32, 2, 8}}, nil))
	carrier := make([]float32, len(video)+len(audio))
	testcheck.NoError(t, s.startClip(t.Context(), r, carrier))
	if !slices.Equal(carrier[:len(video)], video) || carrier[len(video)] != 3*refCarry || carrier[len(carrier)-1] != 4*refCarry {
		t.Fatal("saved video or audio changed on the sampler clock")
	}
	s.Source = &Ref2VASource{Root: t.TempDir(), Video: SourceVideo{Width: 32, Height: 32, Frames: 22, Channels: 3, Pixels: make([]float32, 3*22*32*32)}}
	if err := s.startClip(t.Context(), r, carrier); err == nil {
		t.Fatal("accepted two starts")
	}
	s.Start = ""
	s.DrivingAudio = audio
	if err := s.startClip(t.Context(), r, carrier); err == nil || errors.Is(err, os.ErrNotExist) {
		t.Fatalf("source on a different grid reached the weights: %v", err)
	}
	s.Frames = s.Source.Video.Frames
	r.Frames, r.Ticks = 7, 37
	if err := s.startClip(t.Context(), r, carrier); err == nil || errors.Is(err, os.ErrNotExist) {
		t.Fatalf("audio on a different clock reached the weights: %v", err)
	}
	s.DrivingAudio = make([]float32, 32*2*37)
	if err := s.startClip(t.Context(), r, carrier); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("valid driving audio and video should reach the missing VAE: %v", err)
	}
}

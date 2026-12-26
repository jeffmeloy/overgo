package latentvideo

import (
	"context"
	"errors"
	"image"
	"math"
	"slices"
	"testing"

	"overgo/internal/media"
	"overgo/internal/recipecontract"
	"overgo/internal/testcheck"
)

func TestRealitaAudioWindow(t *testing.T) {
	line := media.DecodedAudio{Format: recipecontract.AudioFormat{SampleRate: 32000, Channels: 2}, Samples: []float32{.1, -.1, .2, -.2, .3, -.3}}
	wave := make([]float32, 6)
	testcheck.NoError(t, realitaWave(t.Context(), wave, line, 1))
	if !slices.Equal(wave, []float32{.2, .3, 0, -.2, -.3, 0}) {
		t.Fatalf("stereo order or padding %v", wave)
	}
	// At 48->32 kHz an impulse at t=0 has gain .99*2/3.
	// The half-second read starts at a nonzero resampler phase.
	line = media.DecodedAudio{Format: recipecontract.AudioFormat{SampleRate: 48000, Channels: 1}, Samples: make([]float32, 48000)}
	line.Samples[0], line.Samples[24000] = 1, -1
	full := make([]float32, 2*32000)
	testcheck.NoError(t, realitaWave(t.Context(), full, line, 0))
	if full[0] != float32(.66) || !slices.Equal(full[:32000], full[32000:]) {
		t.Fatal("wrong gain or missing mono duplication")
	}
	wave = make([]float32, 6)
	testcheck.NoError(t, realitaWave(t.Context(), wave, line, 15999))
	if !slices.Equal(wave[:3], full[15999:16002]) || !slices.Equal(wave[:3], wave[3:]) {
		t.Fatalf("resampler phase reset %v", wave)
	}
}

func TestRealitaRequestBoundary(t *testing.T) {
	r := RealitaRequest{Portrait: image.NewRGBA(image.Rect(0, 0, 64, 32)), Width: 64, Height: 32, Prompt: "A face.", Motion: "Speaks.",
		DrivingAudio: media.DecodedAudio{Format: recipecontract.AudioFormat{SampleRate: 32000, Channels: 1}, Samples: []float32{.2}}}
	if p := testcheck.Must(r.plan())(t); p.Frames != 22 || p.VisibleFrames != 1 || p.SampleAt(1) != 1 {
		t.Fatalf("one sample plan %+v", p)
	}
	sink := func(RealitaFrame) error { t.Fatal("unexpected frame"); return nil }
	ctx, cancel := context.WithCancelCause(t.Context())
	stop := errors.New("interrupted")
	cancel(stop)
	if err := StreamRealita(ctx, "missing", r, sink); !errors.Is(err, stop) {
		t.Fatalf("cancellation %v", err)
	}
	for _, invalid := range []func(*RealitaRequest){
		func(r *RealitaRequest) { r.Portrait = nil },
		func(r *RealitaRequest) { r.Prompt = " " },
		func(r *RealitaRequest) { r.Motion = "" },
		func(r *RealitaRequest) { r.Seed = -1 },
		func(r *RealitaRequest) { r.Width = 33 },
		func(r *RealitaRequest) { r.DrivingAudio.Format.Channels = 0 },
		func(r *RealitaRequest) { r.DrivingAudio.Samples = []float32{float32(math.NaN())} },
	} {
		bad := r
		invalid(&bad)
		if _, err := bad.plan(); err == nil {
			t.Fatal("accepted invalid request")
		}
	}
}

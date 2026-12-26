package latentvideo

import (
	"context"
	"errors"
	"image"
	"math"
	"slices"
	"testing"
	"testing/synctest"

	"overgo/internal/media"
	"overgo/internal/recipecontract"
	"overgo/internal/testcheck"
)

func TestRealitaAudioHandoff(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		plan := testcheck.Must(NewRealitaPlan(56))(t)
		stop := errors.New("audio weights unavailable")
		line := media.DecodedAudio{Format: recipecontract.AudioFormat{SampleRate: audioRate, Channels: 1}}
		for _, interrupt := range []bool{false, true} {
			ctx, cancel := context.WithCancel(t.Context())
			d := audioDecoder{ctx: ctx, streams: 1, err: stop}
			out := make(chan realitaAudioChunk)
			go d.prepareAudio(plan, line, out)
			synctest.Wait() // the consumer has not yet finished prefill
			if interrupt {
				cancel()
				synctest.Wait()
			} else if result := <-out; !errors.Is(result.err, stop) || result.latent != nil {
				t.Fatal("lost the encoder error")
			}
			cancel()
			if _, ok := <-out; ok {
				t.Fatal("unexpected audio after interruption or failure")
			}
		}
	})
}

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
	full := make([]float32, 32000)
	testcheck.NoError(t, realitaWave(t.Context(), full, line, 0))
	if full[0] != float32(.66) {
		t.Fatal("wrong gain")
	}
	wave = make([]float32, 3)
	testcheck.NoError(t, realitaWave(t.Context(), wave, line, 15999))
	if !slices.Equal(wave, full[15999:16002]) {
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

// Only the model's visual and text inputs affect the prepared states.
// A new reply must still use its own speech, sampler and time grid.
func TestRealitaConditioningInputs(t *testing.T) {
	pic := image.NewNRGBA(image.Rect(0, 0, 32, 32))
	r := RealitaRequest{Width: 32, Height: 32, Prompt: "portrait", Motion: "smile", Portrait: pic}
	key := r.conditionKey()
	r.Seed++
	r.DrivingAudio.Samples = []float32{1, 0}
	r.Portrait = image.NewNRGBA(pic.Bounds())
	if r.conditionKey() != key {
		t.Fatal("a new reply lost identical conditioning")
	}
	for _, change := range []func(*RealitaRequest){
		func(a *RealitaRequest) { a.Width *= 2 }, func(a *RealitaRequest) { a.Height *= 2 },
		func(a *RealitaRequest) { a.Prompt = "profile" }, func(a *RealitaRequest) { a.Motion = "wave" },
		func(a *RealitaRequest) { a.Portrait.(*image.NRGBA).Pix[0]++ },
	} {
		next := r
		change(&next)
		if next.conditionKey() == key {
			t.Fatal("a different visual request reused the previous states")
		}
	}
}

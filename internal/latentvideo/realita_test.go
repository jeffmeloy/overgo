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
			go d.prepareAudio(plan, RealitaRequest{DrivingAudio: line}, out)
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

// Every committed tick must see the same samples it would have seen from
// the complete waveform, even if a block ends inside the sinc support.
func TestRealitaGrowingSpeech(t *testing.T) {
	for _, rate := range []int{24000, 32000, 44100, 96000} {
		for _, count := range []int{1, rate * 17 / 24, rate*22/24 + 1, rate*3 + 1} {
			full := media.DecodedAudio{Format: recipecontract.AudioFormat{SampleRate: uint64(rate), Channels: 1}, Samples: make([]float32, count)}
			for i := range full.Samples {
				full.Samples[i] = float32(i%29) / 29
			}
			r := RealitaRequest{DrivingAudio: full}
			r.DrivingAudio.Samples = full.Samples[:1:1]
			pos := 1
			r.NextSpeech = func(context.Context) ([]float32, error) {
				if pos == count {
					return nil, nil
				}
				lo := pos
				pos = min(pos+137, count)
				return full.Samples[lo:pos], nil
			}
			p := testcheck.Must(NewRealitaSpeechPlan(media.AvatarSpeechSeconds*rate, rate))(t)
			want := testcheck.Must(NewRealitaSpeechPlan(count, rate))(t)
			for i := 0; i < p.Chunks; i++ {
				if r.NextSpeech != nil {
					p = testcheck.Must(r.speechWindow(t.Context(), p, i))(t)
				}
				chunk := testcheck.Must(p.Chunk(i))(t)
				if chunk != testcheck.Must(want.Chunk(i))(t) || i == 0 && count > rate && pos == count {
					t.Fatalf("wrong extent or waited for whole reply at %d Hz, chunk %d of %d samples", rate, i, count)
				}
				start := chunk.AudioStart * audioHop
				a, b := make([]float32, chunk.AudioEnd*audioHop-start), make([]float32, chunk.AudioEnd*audioHop-start)
				testcheck.NoError(t, realitaWave(t.Context(), a, r.DrivingAudio, start))
				testcheck.NoError(t, realitaWave(t.Context(), b, full, start))
				if !slices.Equal(a, b) {
					t.Fatalf("partial sinc support at %d Hz chunk %d", rate, i)
				}
			}
			if p != want || r.NextSpeech != nil || !slices.Equal(r.DrivingAudio.Samples, full.Samples) {
				t.Fatal("wrong final clock or samples")
			}
		}
	}
	p := testcheck.Must(NewRealitaSpeechPlan(24000, 24000))(t)
	stop := errors.New("speech failed")
	for _, block := range [][]float32{nil, {}, {float32(math.NaN())}, make([]float32, 24000)} {
		r := RealitaRequest{DrivingAudio: media.DecodedAudio{Format: recipecontract.AudioFormat{SampleRate: 24000, Channels: 1}, Samples: []float32{0}},
			NextSpeech: func(context.Context) ([]float32, error) {
				if block == nil {
					return nil, stop
				}
				return block, nil
			}}
		if _, err := r.speechWindow(t.Context(), p, 0); err == nil || block == nil && !errors.Is(err, stop) {
			t.Fatalf("invalid block: %v", err)
		}
	}
}

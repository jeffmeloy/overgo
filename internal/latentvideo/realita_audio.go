package latentvideo

import (
	"context"
	"math"

	"overgo/internal/media"
)

// OpenSenseNova/SenseNova-Realita a1441c2c15a4f2fae312bacb2f58ed23d1605ebc,
// models/vae.py CausalAudioEncoder.encode_until. Re-encode the bounded
// prefix ending at this chunk. Never replace an already committed tick.
const realitaAudioWindow = 15 * audioRate / audioHop

type realitaAudioChunk struct {
	latent []float32
	err    error
}

// The unbuffered handoff keeps the host at most one chunk ahead of the
// device. The first chunk runs during prefill, later ones during sampling.
func (d *audioDecoder) prepareAudio(plan RealitaPlan, line media.DecodedAudio, out chan<- realitaAudioChunk) {
	defer close(out)
	for i := range plan.Chunks {
		if d.ctx.Err() != nil {
			return
		}
		chunk, err := plan.Chunk(i)
		var z []float32
		if err == nil {
			z, err = d.driving(line, chunk)
		}
		if err != nil {
			select {
			case <-d.ctx.Done():
			case out <- realitaAudioChunk{err: err}:
			}
			return
		}
		select {
		case <-d.ctx.Done():
			return
		case out <- realitaAudioChunk{latent: z}:
		}
	}
}

func (d *audioDecoder) driving(source media.DecodedAudio, chunk RealitaChunk) ([]float32, error) {
	start := max(0, chunk.AudioEnd-realitaAudioWindow)
	n := (chunk.AudioEnd - start) * audioHop
	wave := make([]float32, d.streams*n)
	if err := realitaWave(d.ctx, wave, source, start*audioHop); err != nil {
		return nil, err
	}
	return d.encode(wave, chunk.AudioEnd-chunk.AudioStart)
}

// data.py _load_audio uses torchaudio 2.11.0 functional.resample, default
// Hann sinc with six zero crossings and 0.99 rolloff. Evaluate only the
// requested samples, with phase relative to the recording, then zero-pad.
// Mono is expanded to stereo at latent packing.
func realitaWave(ctx context.Context, wave []float32, source media.DecodedAudio, start int) error {
	rate, channels := int(source.Format.SampleRate), int(source.Format.Channels)
	count, n := len(source.Samples)/channels, len(wave)/channels
	limit := min(start+n, (count*audioRate+rate-1)/rate)
	gcd, b := rate, audioRate
	for b != 0 {
		gcd, b = b, gcd%b
	}
	from, to := rate/gcd, audioRate/gcd
	const zeros = 6
	base := float64(min(from, to)) * 0.99
	width := int(math.Ceil(zeros * float64(from) / base))
	for i := start; i < limit; i++ {
		if err := context.Cause(ctx); err != nil {
			return err
		}
		if rate == audioRate {
			for c := range channels {
				wave[c*n+i-start] = source.Samples[i*channels+c]
			}
			continue
		}
		origin, phase := (i/to)*from, float32(i%to)/float32(to)
		center := i * from / to
		for j := max(0, center-width); j < min(count, center+width+1); j++ {
			t := (float32(j-origin)/float32(from) - phase) * float32(base)
			if t <= -zeros || t >= zeros {
				continue
			}
			t *= math.Pi
			window := float32(math.Cos(float64(t / zeros / 2)))
			sinc := float32(1)
			if t != 0 {
				sinc = float32(math.Sin(float64(t))) / t
			}
			tap := sinc * (window * window * float32(base/float64(from)))
			for c := range channels {
				wave[c*n+i-start] += source.Samples[j*channels+c] * tap
			}
		}
	}
	return context.Cause(ctx)
}

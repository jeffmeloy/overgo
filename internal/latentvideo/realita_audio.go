package latentvideo

import (
	"context"
	"errors"
	"math"

	"overgo/internal/checked"
	"overgo/internal/media"
)

// OpenSenseNova/SenseNova-Realita a1441c2c15a4f2fae312bacb2f58ed23d1605ebc,
// models/vae.py CausalAudioEncoder.encode_until. Re-encode the bounded
// prefix ending at this chunk. Never replace an already committed tick.
const realitaAudioWindow = 15 * audioRate / audioHop

type realitaAudioChunk struct {
	latent []float32
	speech []float32
	final  bool
	plan   RealitaPlan
	err    error
}

// Pull enough input for the whole sinc support at the right boundary.
// Only the final, successful end of speech permits zero padding.
func (r *RealitaRequest) speechWindow(ctx context.Context, p RealitaPlan, i int) (RealitaPlan, error) {
	chunk, err := p.Chunk(i)
	if err != nil {
		return p, err
	}
	line := &r.DrivingAudio
	channels := int(line.Format.Channels)
	need := (chunk.AudioEnd*audioHop-1)*p.SampleRate/audioRate + 1
	if p.SampleRate != audioRate {
		need += realitaSincWidth(p.SampleRate)
	}
	for len(line.Samples)/channels < need || i == p.Chunks-1 {
		block, err := r.NextSpeech(ctx)
		if err != nil {
			return p, err
		}
		if block == nil {
			r.NextSpeech = nil
			return NewRealitaSpeechPlan(len(line.Samples)/channels, p.SampleRate)
		}
		if len(block) == 0 || len(block)%channels != 0 || len(block) > p.Samples*channels-len(line.Samples) || !checked.AllFinite32(block) {
			return p, errors.New("realita: invalid speech block or live reply too long")
		}
		line.Samples = append(line.Samples, block...)
	}
	return p, nil
}

// The unbuffered handoff keeps the host at most one chunk ahead of the
// device. The first chunk runs during prefill, later ones during sampling.
func (d *audioDecoder) prepareAudio(plan RealitaPlan, request RealitaRequest, out chan<- realitaAudioChunk) {
	defer close(out)
	var previous []float32
	live := request.NextSpeech != nil
	for i := 0; i < plan.Chunks; i++ {
		if d.ctx.Err() != nil {
			return
		}
		var err error
		if request.NextSpeech != nil {
			plan, err = request.speechWindow(d.ctx, plan, i)
		}
		var chunk RealitaChunk
		if err == nil {
			chunk, err = plan.Chunk(i)
		}
		var z []float32
		if err == nil {
			previous, err = d.audioFeatures(request.DrivingAudio, previous, chunk, realitaAudioWindow)
			if err == nil {
				z, err = d.encode(previous, chunk.AudioEnd-chunk.AudioStart)
			}
		}
		if err != nil {
			select {
			case <-d.ctx.Done():
			case out <- realitaAudioChunk{err: err}:
			}
			return
		}
		next := realitaAudioChunk{latent: z, plan: plan}
		if live {
			next.speech = request.DrivingAudio.Samples
			next.final = request.NextSpeech == nil
		}
		select {
		case <-d.ctx.Done():
			return
		case out <- next:
		}
	}
}

// Bound the distance from a tick to either edge of its convolutional
// receptive field. Each residual unit has one dilated filter and a 1x1.
// Strided filters span [-pad, 2*stride-1-pad] at the incoming sample rate.
func encoderMarginTicks() int {
	margin, step := audioEncoderTaps/2, 1
	for _, stride := range audioEncoderStrides {
		for _, dilation := range audioEncoderDilations {
			margin += step * (audioEncoderTaps / 2) * dilation
		}
		pad := (stride + 1) / 2
		margin += step * max(pad, 2*stride-1-pad)
		step *= stride
	}
	margin += step * (audioEncoderLast / 2)
	return (margin + audioHop - 1) / audioHop
}

// Only the convolutional features strictly inside the previous window
// remain valid. Recompute both margins when the left boundary moves,
// and always run causal attention over the entire new window.
func (d *audioDecoder) audioFeatures(source media.DecodedAudio, previous []float32, chunk RealitaChunk, window int) ([]float32, error) {
	if d.weights == nil {
		d.weights = make(map[string][]float32)
	}
	start, end := max(0, chunk.AudioEnd-window), chunk.AudioEnd
	encode := func(lo, hi int) ([]float32, error) {
		wave := make([]float32, d.streams*(hi-lo)*audioHop)
		if err := realitaWave(d.ctx, wave, source, lo*audioHop); err != nil {
			return nil, err
		}
		features := d.encoder(wave)
		return features, d.err
	}
	rows := d.streams * audioLatentWidth
	old := len(previous) / rows
	margin := encoderMarginTicks()
	shift := start - (chunk.AudioStart - old)
	left, right := 0, chunk.AudioStart-start-margin
	if shift > 0 {
		left = margin
	}
	// A full pass is cheaper when the two expanded margins overlap.
	if old == 0 || right <= 2*left+margin {
		return encode(start, end)
	}
	var head []float32
	var err error
	if left > 0 {
		head, err = encode(start, start+2*left)
		if err != nil {
			return nil, err
		}
	}
	tail, err := encode(start+right-margin, end)
	if err != nil {
		return nil, err
	}
	n := end - start
	features := make([]float32, rows*n)
	for i := range rows {
		dst := features[i*n:][:n]
		copy(dst[:left], head[i*2*left:])
		copy(dst[left:right], previous[i*old+shift+left:])
		copy(dst[right:], tail[i*(n-right+margin)+margin:])
	}
	return features, nil
}

const realitaZeros = 6

func realitaSincWidth(rate int) int {
	return int(math.Ceil(realitaZeros * float64(rate) / (float64(min(rate, audioRate)) * 0.99)))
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
	base := float64(min(from, to)) * 0.99
	width := realitaSincWidth(rate)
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
			if t <= -realitaZeros || t >= realitaZeros {
				continue
			}
			t *= math.Pi
			window := float32(math.Cos(float64(t / realitaZeros / 2)))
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

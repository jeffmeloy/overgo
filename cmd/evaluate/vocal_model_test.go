//go:build modeltest

package main

import (
	"encoding/binary"
	"math"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/bookstudio"
	"overgo/internal/dataroot"
	"overgo/internal/media"
	"overgo/internal/mediacapability"
	"overgo/internal/overgodbtest"
	"overgo/internal/testcheck"
)

// TestNativeGuideMatchesPinnedSeparator compares a complete forward pass
// against an independent CPU calculation with PyTorch 2.12.0 float32 STFT,
// RMSNorm, linear, scaled_dot_product_attention (GQA), GELU and ISTFT, from
// the architecture at d3ff400db0c72c236775ecc82e038f3117e52bf8. Neither
// calculation imports the publisher's code. The captured input used direct
// sinc interpolation of the fixture and was bit-identical after PCM16.
func TestNativeGuideMatchesPinnedSeparator(t *testing.T) {
	ctx := t.Context()
	model := filepath.Join(testcheck.Must(dataroot.Resolve())(t).Models, "Mini-BS-RoFormer-18M")
	const rate, n = 44100, 17393
	decode := func(data []byte) media.DecodedAudio {
		audio, _, err := media.DecodeAudio(ctx, data, uint64(len(data)))
		testcheck.NoError(t, err)
		return audio
	}
	speech := decode(testcheck.Must(os.ReadFile(testcheck.FixturePath(t, "fixtures/pockettts/_go_generated.wav")))(t))
	voice := testcheck.Must(media.ResampleTo(ctx, speech.Samples, int(speech.Format.SampleRate), rate))(t)[6000 : 6000+n]
	// Off-centre speech in independent noise, ending mid-hop.
	mix := make([]float32, 2*n)
	state := uint32(1)
	for i := range mix {
		state = 1664525*state + 1013904223
		mix[i] = voice[i/2]*[2]float32{1, .75}[i%2] + float32(int(state>>16)-32768)/(1<<21)
	}
	wav := testcheck.Must(media.EncodeWAVPCM16(mix, rate))(t)
	// The encoder is mono. Describe the interleaved payload as stereo.
	binary.LittleEndian.PutUint16(wav[22:], 2)
	binary.LittleEndian.PutUint32(wav[28:], rate*4)
	binary.LittleEndian.PutUint16(wav[32:], 4)
	in := decode(wav)
	out := testcheck.Must(mediacapability.SeparateVocal(ctx, model, in))(t)
	const frames, bands, width, bins = 34, 62, 256, 1025
	if len(out.Bands) != frames*bands*width || len(out.Mask) != frames*bins*4 || len(out.Samples) != n || !slices.Equal(in.Samples, decode(wav).Samples) {
		t.Fatalf("unexpected shapes or changed mix: bands %d, mask %d, samples %d", len(out.Bands), len(out.Mask), len(out.Samples))
	}
	// Use one PCM16 step at unity as the absolute comparison scale for
	// band projections and masks. Compare whole-tensor RMS at that relative
	// precision and waveform samples at the reference guide's peak scale.
	const step = 1.0 / -math.MinInt16
	for _, stage := range []struct {
		name   string
		values []float32
		rms    float64
	}{
		{"band projections", out.Bands, 0.46930630156947645},
		{"complex masks", out.Mask, 0.07067324108804159},
		{"guide", out.Samples, 0.006549964175418349},
	} {
		var sum float64
		for _, x := range stage.values {
			sum += float64(x) * float64(x)
		}
		testcheck.RequireClose(t, stage.name+" RMS", math.Sqrt(sum/float64(len(stage.values))), stage.rms, step*stage.rms)
	}
	probe := make([]float32, bands)
	for b := range bands {
		probe[b] = out.Bands[(16*bands+b)*width]
	}
	testcheck.RequireWithin(t, "one projection per band", probe, []float32{
		0.231747195, 0.13095516, -0.013547333, -0.195584223, -0.107450791, -0.14719677,
		0.596267462, -0.107238546, 0.0466909297, 0.168582916, 0.107641362, -0.229123011,
		-0.418214321, 0.694238245, 0.0162985884, -0.0945258439, 0.103327855, -0.285227835,
		0.312499821, 0.161561862, -0.408276677, -0.0652846545, -0.314845979, -0.181101531,
		-0.18466112, -0.228197932, 0.375995636, -0.0544758663, -0.388956487, 0.177538082,
		0.0826620162, 0.473465085, -0.0751508772, -0.00928526372, 0.455467314, -0.557703197,
		0.145165116, -0.000655017793, -0.217987493, 0.693265438, 0.17433399, 0.118506834,
		-0.52242434, 0.203336418, 1.00279665, -0.487355828, -1.20528436, -0.264332831,
		-0.0197126567, -0.0909021497, 0.969627917, 0.152803242, 0.314333588, -0.283142,
		-0.741391599, -0.224358216, -0.103621766, -1.11759889, 0.0264792889, -1.03383541,
		-1.65756047, -1.66067493,
	}, step)
	// Both channels and phases on either side of each change in band width.
	probe = probe[:0]
	for _, bin := range []int{0, 1, 47, 48, 95, 96, 191, 192, 383, 384, 767, 768, 895, 896, 1024} {
		i := (16*bins + bin) * 4
		probe = append(probe, out.Mask[i:i+4]...)
	}
	testcheck.RequireWithin(t, "complex vocal mask", probe, []float32{
		-0.0126104504, -0.0202553757, -0.00987029076, -0.0575060062, 0.0072593689, 0.000976130366,
		2.91019678e-05, -0.00260764197, -0.016748026, -0.00453266315, -0.0135421753, -0.00284336042,
		-0.00150794536, 0.01693983, -0.00363961607, 0.0118206022, 0.0576422065, 0.00157954544,
		0.0242354833, 0.0134030292, 0.0739439428, -0.0094185574, 0.0423099324, 0.00349102775,
		0.0718240216, -0.00255704671, 0.0776393712, -0.0036987341, 0.240811795, -0.00189528312,
		0.252721012, 0.00172618264, 0.0101530626, 0.00292066368, 0.0122415051, -0.00343774096,
		0.0522748232, -0.00228341576, 0.0482496172, 0.000145853672, 0.0183448717, 0.000257258303,
		0.0182031468, -0.000297144754, 0.0169891566, 0.00118826504, 0.0131927878, 0.000979654491,
		0.0271251351, -0.000133425114, 0.0285214856, 0.000292412413, 0.016527012, -0.0012163932,
		0.016045101, -0.00150806818, 0.0340282619, -0.0332499705, 0.0181998014, 0.0568379015,
	}, step)
	probe = probe[:0]
	peak := 0
	for i, x := range out.Samples {
		if i%1024 == 0 {
			probe = append(probe, x)
		}
		if math.Abs(float64(x)) > math.Abs(float64(out.Samples[peak])) {
			peak = i
		}
	}
	probe = append(probe, out.Samples[peak], out.Samples[n-1])
	wave := []float32{
		-0.000277162413, 0.000396991963, -0.000108196662, 0.00951120257, -0.00440027425, -0.000685420819,
		0.00460892636, -0.00511981361, -0.0017971521, 0.00387715525, 0.000119904595, 0.0133655649,
		-0.000397071126, -0.000407910091, -0.000565271359, 0.00849147514, 0.0152025288,
		-0.0504969545, 0.0109599419,
	}
	testcheck.RequireWithin(t, "reconstructed guide", probe, wave, step*math.Abs(float64(slices.Min(wave))))
	lag := vocalLag(voice, out.Samples)
	if lag != 0 || peak != 17127 {
		t.Fatalf("vocal lag %d samples, peak %d", lag, peak)
	}

	dir := t.TempDir()
	input, output := filepath.Join(dir, "mix.wav"), filepath.Join(dir, "guide.wav")
	testcheck.NoError(t, os.WriteFile(input, wav, 0600))
	testcheck.NoError(t, writeVocalGuide(ctx, model, input, output))
	guide := testcheck.Must(os.ReadFile(output))(t)
	if !slices.Equal(guide, testcheck.Must(media.EncodeWAVPCM16(out.Samples, rate))(t)) || !slices.Equal(wav, testcheck.Must(os.ReadFile(input))(t)) {
		t.Fatal("manual guide changed the mix or did not preserve the estimate")
	}
	// Import the files using both existing manual selections in a private
	// store. Keep the original stereo file as the delivered mix.
	store := overgodbtest.Open(t, t.TempDir())
	studio := bookstudio.Studio{Store: store, Folder: dir}
	defer studio.Close()
	keep := func(key string, data []byte) artifact.ID {
		c := testcheck.Must(artifact.DocumentContract{Kind: artifact.KindFile, MediaType: media.WAVMediaType, Schema: "overgo/attachment/v1"}.ContentBytes(data))(t)
		testcheck.Must(artifact.Publish(ctx, store, artifact.Batch{Key: key, Contents: []artifact.Content{c}}))(t)
		return c.Descriptor.ID
	}
	recording, candidate := keep("mix", wav), keep("guide", guide)
	source := []bookstudio.AudioSource{{Parts: []artifact.ID{candidate}}}
	film := testcheck.Must(studio.Create(ctx, bookstudio.Film{Script: bookstudio.Script{Title: "Voice"}, Production: bookstudio.Production{
		Mode: "avatar-audio", Recording: recording, Stem: source,
		Presenters: []bookstudio.Presenter{{ID: "reader", Framing: "bust", Layout: "full"}},
		Guides:     []bookstudio.SpeakerGuide{{Speaker: "reader", Sources: source}},
	}}, ""))(t)
	track := film.Soundtrack
	if track == nil || track.Samples != n || track.Rate != rate || len(track.Mix) != 1 || len(track.Guide) != 1 || len(track.Guides["reader"]) != 1 ||
		track.Mix[0].File != recording || track.Guide[0].File != candidate || track.Guides["reader"][0].File != candidate {
		t.Fatalf("manual guide lost alignment or replaced the mix: %+v", track)
	}
}

// Search one STFT hop either way on a common span. Leave all scores
// on the original clock even when the best shift is nonzero.
func vocalLag(voice, guide []float32) int {
	const hop = 512
	best, lag := math.Inf(-1), 0
	for shift := -hop; shift <= hop; shift++ {
		var dot float64
		for i := hop; i < len(voice)-hop; i++ {
			dot += float64(voice[i]) * float64(guide[i+shift])
		}
		if dot > best {
			best, lag = dot, shift
		}
	}
	return lag
}

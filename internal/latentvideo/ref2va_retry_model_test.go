//go:build modeltest

package latentvideo

import (
	"bytes"
	"context"
	"errors"
	"os"
	"slices"
	"strings"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/cuda/driver"
	"overgo/internal/overgodbtest"
	"overgo/internal/processmeasure"
	"overgo/internal/testcheck"
)

// One isolated store per test process. Exercise the same exclusive
// session as the serving path without relying on a stamped test binary.
func TestH3ChainStageReuse(t *testing.T) {
	f := savedAvatar(t, 0)
	r := &f.runtime
	var session Ref2VASession
	selection := testcheck.Must(Ref2VA().Content())(t).Descriptor.ID
	testcheck.NoError(t, session.bind(r.root, selection))
	t.Cleanup(func() { testcheck.NoError(t, errors.Join(r.Close(), session.Close())) })
	r.retry = ref2vaRetry{store: overgodbtest.Open(t, t.TempDir()), execution: "isolated", selection: selection}
	r.last, r.playback = &session.last, &session.playback
	var cold []byte
	var edit Ref2VAClips
	var firstGuide []float32
	var files [3]artifact.ID
	for attempt := range 2 {
		ctx, log := processmeasure.WithDeviceStages(t.Context(), driver.StagePeakBytes, driver.ResetStagePeakBytes)
		start := time.Now()
		draw := testcheck.Must(r.prepare(ctx, f.request))(t)
		clips := testcheck.Must(r.integrate(ctx, draw))(t)
		mp4 := testcheck.Must(r.decode(ctx, clips))(t)
		elapsed := time.Since(start)
		hits := 0
		var peak uint64
		for _, part := range testcheck.Must(log.Parts())(t) {
			t.Log(part.Name, part.Wall, part.PeakDeviceBytes)
			peak = max(peak, part.PeakDeviceBytes)
			if strings.HasPrefix(part.Name, "reuse ") {
				hits++
			}
		}
		var size int64
		for i, path := range []string{clips.First, clips.Upscaled, clips.Refined} {
			current := testcheck.Must(artifact.IdentifyFile(artifact.KindFile, path))(t)
			if attempt > 0 && files[i] != current {
				t.Fatal("changed", path)
			}
			files[i] = current
			size += testcheck.Must(os.Stat(path))(t).Size()
		}
		t.Logf("attempt %d elapsed %s peak device %d host %d latent bytes %d retained MP4 %d", attempt, elapsed, peak, testcheck.Must(processmeasure.SelfPeakWorkingSet())(t), size, len(session.playback.clip.Data))
		if hits != attempt*3 {
			t.Fatalf("attempt %d reused %d stages", attempt, hits)
		}
		if attempt == 0 {
			firstGuide = session.last.encoded
			cold = slices.Clone(mp4.Data)
			clear(mp4.Data)
			testcheck.NoError(t, r.Close())
		} else if !bytes.Equal(cold, mp4.Data) || peak != 0 || len(firstGuide) == 0 || &firstGuide[0] != &session.last.encoded[0] {
			t.Fatal("retry changed the clip or ran device work")
		}
		edit = clips
	}
	// A post-production sound edit never feeds the solver. Replace only
	// the track during delivery. A new performance request still redraws.
	late := savedAvatar(t, 1)
	before := playAvatar(t, cold)
	edit.driving = late.clips.driving
	ctx, log := processmeasure.WithDeviceStages(t.Context(), driver.StagePeakBytes, driver.ResetStagePeakBytes)
	changed := testcheck.Must(r.decode(ctx, edit))(t)
	after := playAvatar(t, changed.Data)
	if !bytes.Equal(before.pixels, after.pixels) || after.audio == before.audio || after.audio != playAvatar(t, late.mp4).audio || !slices.Contains(changed.Encoding.Args, "copy") {
		t.Fatal("sound edit changed pictures or kept the wrong performance")
	}
	for _, part := range testcheck.Must(log.Parts())(t) {
		t.Log("sound edit", part.Wall, part.PeakDeviceBytes)
		if part.PeakDeviceBytes != 0 {
			t.Fatal("sound edit decoded pictures")
		}
	}
	// Changing only the picture keeps the decoded generated PCM.
	control := savedAvatar(t, 2)
	edit.driving = nil
	edit.First = control.clips.First
	generated := testcheck.Must(r.decode(t.Context(), edit))(t)
	pcm := session.playback.generated.Samples
	if len(pcm) == 0 || !slices.Contains(generated.Encoding.Args, "copy") {
		t.Fatal("missed generated sound or redrew picture")
	}
	other := testcheck.Must(r.decode(t.Context(), control.clips))(t)
	if &pcm[0] != &session.playback.generated.Samples[0] || playAvatar(t, generated.Data).audio != playAvatar(t, other.Data).audio || bytes.Equal(other.Data, generated.Data) {
		t.Fatal("picture edit redrew or changed sound, or missed picture change")
	}
	cancelled, cancel := context.WithCancel(ctx)
	cancel()
	if _, err := r.decode(cancelled, control.clips); !errors.Is(err, context.Canceled) {
		t.Fatal("cancelled playback hit", err)
	}
}

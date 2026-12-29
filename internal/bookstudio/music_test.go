package bookstudio

import (
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/media"
	"overgo/internal/testcheck"
)

// The left channel carries speech alone. Binary fractions for the gains
// keep both scaled PCM16 signals and their sum exact in float32.
func TestMusicMixKeepsTheOriginalClockAndLevel(t *testing.T) {
	t.Parallel()
	st := newServed(t)
	ctx := t.Context()
	base := make([]float32, 2*mixRate)
	music := make([]float32, 2*mixRate)
	for i := range mixRate {
		base[i] = 0.25
		music[mixRate+i] = float32(i) / mixRate
	}
	store := func(pcm []float32) artifact.ID {
		return st.keep(testcheck.Must(media.EncodePlanarWAVPCM16(pcm, mixRate, 2))(t), media.WAVMediaType)
	}
	left, right := store(base), store(music)
	p := Production{Mode: movie, Music: []MusicTrack{{File: right, Level: 25}, {File: right, Scene: "river", Level: 50}}}
	f := Film{Production: p, Script: Script{Scenes: []Scene{{ID: "river"}}}}
	testcheck.NoError(t, st.checkMusic(ctx, &f, Production{}))
	if !slices.Contains(f.files(), right) {
		t.Fatal("lost dependency")
	}
	locked := p
	locked.Locks.Sound = true
	if locked.checkLocks(Production{Mode: movie}) == nil {
		t.Fatal("removed locked music")
	}
	for _, bad := range []MusicTrack{{File: right, Level: 101}, {File: right, Level: 10, Scene: "unknown"}, {File: right, Level: 0}} {
		f.Production.Music = []MusicTrack{bad}
		if st.checkMusic(ctx, &f, p) == nil {
			t.Fatal("accepted", bad)
		}
	}
	const q = mixRate / 4
	spans := p.musicSpans([]Screen{{Scene: "bank", Samples: q}, {Scene: "river", At: q, Samples: q}, {Scene: "river", At: 2 * q, Samples: q}, {Scene: "bank", At: 3 * q, Samples: q}}, mixRate)
	for _, from := range []int{0, q + frameSamples(), 3 * q} {
		to := mixRate
		files := append(musicFiles(spans, from, to), left)
		testcheck.NoError(t, st.stored(ctx, files, func(dir string) error {
			args := []string{"-i", left.DigestHex()}
			filters := []string{fmt.Sprintf("[0:a]atrim=start_sample=%d,asetpts=PTS-STARTPTS[voice]", from)}
			mixed := mixMusic(spans, from, to, mixRate, "voice", func(file artifact.ID) int {
				args = append(args, "-i", file.DigestHex())
				return len(args)/2 - 1
			}, func(format string, values ...any) { filters = append(filters, fmt.Sprintf(format, values...)) })
			_, err := ffmpeg(ctx, dir, append(args, "-filter_complex", strings.Join(filters, ";"), "-map", "["+mixed+"]", "-c:a", "pcm_f32le", "mix.wav")...)
			if err != nil {
				return err
			}
			data := testcheck.Must(os.ReadFile(filepath.Join(dir, "mix.wav")))(t)
			audio, _, err := media.DecodeAudio(ctx, data, 2*mixRate)
			if err != nil {
				return err
			}
			if len(audio.Samples) != 2*(to-from) {
				t.Fatal("duration", len(audio.Samples))
			}
			for i := from; i < to; i++ {
				want := media.StoredPCM16(music[mixRate+i]) / 4
				if i >= q && i < 3*q {
					want += media.StoredPCM16(music[mixRate+i-q]) / 2
				}
				frame := audio.Samples[2*(i-from):]
				if frame[0] != 0.25 || frame[1] != want {
					t.Fatalf("range %d, sample %d: %v, want [0.25 %g]", from, i, frame[:2], want)
				}
			}
			return nil
		}))
	}
}

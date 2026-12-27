package audiodsp

import (
	"slices"
	"testing"

	"overgo/internal/testcheck"
)

func TestTransientsOnThePictureClock(t *testing.T) {
	t.Parallel()
	const rate, fps = 44100, 24
	samples := make([]float32, 2*rate*2+2)
	measure := func() []Transient { return testcheck.Must(Transients(t.Context(), samples, 2, rate, fps))(t) }
	if hits := measure(); len(hits) != 0 {
		t.Fatalf("silence suggested %v", hits)
	}
	samples[0], samples[1] = .75, -.75
	if got := measure(); !slices.Equal(got, []Transient{{0, .75}}) {
		t.Fatalf("opening attack %v", got)
	}
	// A quiet room floor with an abrupt start and a silent tail.
	for i := range samples[:2*rate] {
		samples[i] = float32(i%13-6) / 1000
	}
	if hits := measure(); len(hits) != 0 {
		t.Fatalf("quiet room suggested %v", hits)
	}
	// The first impulse cancels in mono. The second is right-channel
	// only, a sample before a frame boundary on the fractional clock.
	first, second := 5*rate/fps, 2*rate-1
	samples[first*2], samples[first*2+1] = .75, -.75
	samples[second*2+1] = -.5
	if got, want := measure(), []Transient{{first, .75}, {47 * rate / fps, .5}}; !slices.Equal(got, want) {
		t.Fatalf("impulses %v, want %v", got, want)
	}
}

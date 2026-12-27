//go:build modeltest

package audioparity

import (
	"math"
	"os"
	"path/filepath"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/speechactivity"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// The CPU reference is FireRedAed.detect on its overlapping example, with
// the stock thresholds, frame geometry and postprocessor. Keep all three
// probability columns and compare each published boundary in samples.
func TestEventDetectorAgainstSource(t *testing.T) {
	var ref struct {
		Source        string                  `json:"source_commit"`
		Recording     string                  `json:"recording_sha256"`
		Seconds       map[string][][2]float64 `json:"seconds"`
		Probabilities map[string][]float32    `json:"probabilities"`
	}
	readAudioFixtureJSON(t, "testdata/aed_reference.json", &ref)
	if ref.Source != "c30ec49e8cc69642b0ee65362eba11b9d11c6e54" || len(ref.Seconds) != 3 {
		t.Fatal("event reference identity or class count differs")
	}
	roots := testcheck.Must(dataroot.Resolve())(t)
	root := filepath.Join(roots.Models, "FireRedVAD")
	read := func(name string) []byte { return testcheck.Must(os.ReadFile(filepath.Join(root, name)))(t) }
	digest := func(data []byte) string { return testutil.ArtifactBytesID(t, artifact.KindFile, data).DigestHex() }
	policy := testcheck.Must(activityPolicy())(t)
	if digest(read("FireRedVAD/"+policy.Source.EventSource)) != policy.Source.EventSHA256 {
		t.Fatal("event policy source differs")
	}
	clip := read("FireRedVAD/assets/event.wav")
	if digest(clip) != ref.Recording {
		t.Fatal("event recording differs")
	}
	reviewed, ok, err := ActivityDetectorFor(digest(read("AED/model.pth.tar")), digest(read("AED/cmvn.ark")))
	if err != nil || !ok {
		t.Fatalf("event detector: %v", err)
	}
	d := testcheck.Must(speechactivity.NewOfflineDetector(t.Context(), filepath.Join(root, "AED/model.pth.tar"), reviewed.Network, reviewed.Frontend, reviewed.Policy, reviewed.Events, vadReferenceBytes))(t)
	events, cols, err := d.DetectEvents(t.Context(), speechactivity.DetectionRequest{Audio: clip, MaximumSamples: uint64(len(clip)), MemoryBytes: vadReferenceBytes})
	testcheck.NoError(t, err)
	if len(events) != len(ref.Seconds) || len(cols) != len(ref.Seconds) {
		t.Fatal("class count differs")
	}
	for name, bounds := range ref.Seconds {
		want := ref.Probabilities[name]
		t.Logf("%s frames=%d max error=%g spans=%v", name, len(cols[name]), testcheck.MaxAbsDiff(cols[name], want), events[name])
		if len(want) != 2200 || len(events[name]) != len(bounds) {
			t.Fatalf("%s frame or segment count differs", name)
		}
		assertASRBoundary(t, name, cols[name], want, reviewed.Frontend.FFTLength)
		sample := func(seconds float64) uint64 {
			return uint64(math.Round(seconds * float64(reviewed.Frontend.SampleRate)))
		}
		for i, interval := range bounds {
			span := events[name][i].Span
			if span.Start != sample(interval[0]) || span.End != sample(interval[1]) {
				t.Fatalf("%s span %v, expected %v seconds", name, span, interval)
			}
		}
	}
}

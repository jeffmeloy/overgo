//go:build modeltest

package audioparity

import (
	"encoding/json"
	"testing"

	"overgo/internal/speechactivity"
	"overgo/internal/testcheck"
)

type vadBoundaryConfig struct {
	Smoothing  int     `json:"smoothing"`
	Threshold  float64 `json:"threshold"`
	PadStart   uint64  `json:"pad_start"`
	MinSpeech  uint64  `json:"min_speech"`
	MaxSpeech  uint64  `json:"max_speech"`
	MinSilence uint64  `json:"min_silence"`
}

type vadBoundaryCase struct {
	Name          string            `json:"name"`
	Config        vadBoundaryConfig `json:"config"`
	Probabilities []float32         `json:"probabilities"`
	Stream        json.RawMessage   `json:"stream"`
	Offline       []int             `json:"offline"`
	MergeSilence  int               `json:"merge_silence"`
	ExtendSpeech  int               `json:"extend_speech"`
}

func vadBoundaryCases(t *testing.T) []vadBoundaryCase {
	t.Helper()
	var reference struct {
		Source string            `json:"source_commit"`
		Cases  []vadBoundaryCase `json:"cases"`
	}
	readAudioFixtureJSON(t, "testdata/vad_boundaries.json", &reference)
	if reference.Source != "c30ec49e8cc69642b0ee65362eba11b9d11c6e54" || len(reference.Cases) != 22 {
		t.Fatal("boundary source or denominator differs")
	}
	return reference.Cases
}

// verifyVADOfflineBoundaries runs once, as TestVADOfflineAcceptance's
// boundary-reference subtest.
func verifyVADOfflineBoundaries(t *testing.T) {
	t.Parallel()
	for _, fixture := range vadBoundaryCases(t) {
		t.Run(fixture.Name, func(t *testing.T) {
			c := fixture.Config
			config := speechactivity.OfflineConfig{Smoothing: c.Smoothing, Threshold: c.Threshold, MinSpeech: int(c.MinSpeech), MaxSpeech: int(c.MaxSpeech), MinSilence: int(c.MinSilence), MergeSilence: fixture.MergeSilence, ExtendSpeech: fixture.ExtendSpeech}
			got := testcheck.Must(speechactivity.OfflineDecisions(t.Context(), fixture.Probabilities, config, vadReferenceBytes))(t)
			if len(got) != len(fixture.Offline) {
				t.Fatal("offline frame count differs")
			}
			for frame, value := range got {
				if value != (fixture.Offline[frame] != 0) {
					t.Fatalf("offline frame %d differs: %v want %d", frame, value, fixture.Offline[frame])
				}
			}
		})
	}
}

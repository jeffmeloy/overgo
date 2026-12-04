package main

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"strconv"
	"testing"

	"overgo/internal/audiodsp"
	"overgo/internal/dataroot"
	"overgo/internal/dataset"
	"overgo/internal/overgodbtest"
	"overgo/internal/recipecontract"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

func TestAudioFrontendCommandPublishesBoundaryInvariantEvidence(t *testing.T) {
	roots, store := overgodbtest.DataRoot(t)
	testcheck.NoError(t, store.Close())
	t.Setenv(dataroot.Env, filepath.Dir(roots.Store))
	root := roots.Datasets
	samples := []int16{1000, -2000, 3000, -4000, 5000, -6000, 7000, -8000}
	input := filepath.Join(root, "input.wav")
	testcheck.NoError(t, os.WriteFile(input, testutil.MonoPCM16WAV(8, samples), 0o600))
	policy := dataset.AudioInspectionPolicy{MaximumEncodedBytes: 1024, MaximumSamples: 8, ClipThreshold: 1, Admission: recipecontract.AudioAdmissionPolicy{MinimumChannels: 1, MaximumChannels: 1, MaximumAbsoluteDCOffset: 1}}
	config := audiodsp.FrontendConfig{SampleRate: 8, Geometry: recipecontract.AudioFrameGeometry{WindowSamples: 4, HopSamples: 2, FeatureBins: 2}, FFTLength: 4, FrameSpan: 4, PadLeft: 2, PadRight: 2, Padding: "reflect", Window: "rectangular", Mel: audiodsp.MelConfig{Scale: "htk", MaxFrequency: 4}, Log: audiodsp.LogConfig{Base: "natural", GuardMode: "add", Guard: 1e-6, Scale: 1}}
	paths := []string{filepath.Join(root, "policy.json"), filepath.Join(root, "frontend.json")}
	for i, value := range []any{policy, config} {
		data := testcheck.Must(json.Marshal(value))(t)
		testcheck.NoError(t, os.WriteFile(paths[i], data, 0o600))
	}
	var first frontendObservation
	for chunk := 1; chunk <= len(samples); chunk++ {
		args := []string{"-input", input, "-policy", paths[0], "-frontend", paths[1], "-frontend-memory", "1048576", "-chunk-samples", strconv.Itoa(chunk), "-reconstruct", "-trace-frames", "2", "-frame-limit", "4"}
		var output bytes.Buffer
		if err := runAudio(t, args, &output); err != nil {
			t.Fatalf("chunk %d: %v", chunk, err)
		}
		var observation frontendObservation
		testcheck.NoError(t, json.Unmarshal(bytes.Split(output.Bytes(), []byte{'\n'})[0], &observation))
		if observation.Frames != 4 || observation.Values != 8 || observation.SourceMaximumError == nil || *observation.SourceMaximumError != 0 || observation.ReconstructionSamples != 8 || observation.TraceFrames != 2 || len(observation.TraceSHA256) != 64 || observation.FrameLimit != 4 {
			t.Fatalf("observation=%+v", observation)
		}
		if chunk == 1 {
			first = observation
		} else if first.Config != observation.Config || first.FeaturesSHA256 != observation.FeaturesSHA256 || first.ReconstructionSHA256 != observation.ReconstructionSHA256 || first.TraceSHA256 != observation.TraceSHA256 {
			t.Fatalf("chunk %d changed evidence", chunk)
		}
	}
}

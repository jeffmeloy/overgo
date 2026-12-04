package main

import (
	"bytes"
	"encoding/json"
	"flag"
	"io"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/dataset"
	"overgo/internal/overgodbtest"
	"overgo/internal/recipecontract"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// runAudio runs gguf audio with args on its own flag set, writing to output.
func runAudio(t *testing.T, args []string, output io.Writer) error {
	return inspectAudio(t.Context(), flag.NewFlagSet("gguf audio", flag.ContinueOnError), args, output)
}

func TestAudioDecodeCommand(t *testing.T) {
	for _, test := range []struct {
		name     string
		samples  []int16
		accepted bool
	}{
		{"accepted", []int16{16384, -16384}, true},
		{"silent", []int16{0, 0}, false},
	} {
		t.Run(test.name, func(t *testing.T) {
			roots, store := overgodbtest.DataRoot(t)
			testcheck.NoError(t, store.Close())
			t.Setenv(dataroot.Env, filepath.Dir(roots.Store))
			root := roots.Datasets
			input := filepath.Join(root, "input.wav")
			encoded := testutil.MonoPCM16WAV(16000, test.samples)
			testcheck.NoError(t, os.WriteFile(input, encoded, 0o600))
			policy := dataset.AudioInspectionPolicy{MaximumEncodedBytes: 1024, MaximumSamples: 2, ClipThreshold: 1,
				Admission: recipecontract.AudioAdmissionPolicy{MinimumChannels: 1, MaximumChannels: 1, MaximumAbsoluteDCOffset: 1}}
			data, err := json.Marshal(policy)
			testcheck.NoError(t, err)
			policyPath := filepath.Join(root, "policy.json")
			testcheck.NoError(t, os.WriteFile(policyPath, data, 0o600))
			args := []string{"-input", input, "-policy", policyPath}
			var output bytes.Buffer
			err = runAudio(t, args, &output)
			if (err == nil) != test.accepted {
				t.Fatalf("error=%v output=%s", err, &output)
			}
			var result dataset.AudioInspection
			testcheck.NoError(t, json.Unmarshal(bytes.SplitN(output.Bytes(), []byte{'\n'}, 2)[0], &result))
			if result.SignalID.Kind() != artifact.KindEvidence || result.Signal.SampleCount != 2 || !strings.Contains(output.String(), "inspected=1") {
				t.Fatalf("output=%s", &output)
			}
			output.Reset()
			if err := runAudio(t, args, &output); (err == nil) != test.accepted {
				t.Fatalf("repeated inspection: %v", err)
			}
			// A wrong pinned source must fail before inspecting any samples.
			expect := filepath.Join(root, "expect.json")
			testcheck.NoError(t, os.WriteFile(expect, []byte(`{"container_sha256":"wrong","observations":[{}]}`), 0o600))
			output.Reset()
			if err := runAudio(t, append(args, "-expect", expect), &output); err == nil || output.Len() != 0 {
				t.Fatal("wrong source expectation accepted")
			}
		})
	}
}

func TestAudioDecodeCommandRequiresExplicitPolicy(t *testing.T) {
	for _, args := range [][]string{
		nil,
		{"-repo", "store"},
		{"-input", "file", "-policy", "policy", "-column", "bytes"},
	} {
		if err := runAudio(t, args, &bytes.Buffer{}); err == nil {
			t.Fatalf("accepted flags %v", args)
		}
	}
}

package audioparity

import (
	"context"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/overgodbtest"
	"overgo/internal/safetensors"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

func TestTransducerCapturePublication(t *testing.T) {
	t.Parallel()
	// Synthetic publication evidence only: this test does not claim ASR parity.
	election := qualificationElection(t)
	roots, store := overgodbtest.DataRoot(t)
	batch := testcheck.Must(election.Batch("transducer-capture-test/model"))(t)
	if _, err := artifact.CommitBatch(t.Context(), store, batch); err != nil {
		t.Fatal(err)
	}
	dir := filepath.Join(roots.References(), "transducer-capture")
	testcheck.NoError(t, os.MkdirAll(dir, 0o700))
	tensorPath := filepath.Join(dir, "tensors.safetensors")
	testcheck.NoError(t, safetensors.Save(tensorPath, map[string][]float32{"probe": {1}}, map[string][]int{"probe": {1}}, nil))
	tensorBytes := testcheck.Must(os.ReadFile(tensorPath))(t)
	tensorID := testcheck.Must(artifact.IdentifyBytes(artifact.KindFile, tensorBytes))(t)
	source := []byte("# synthetic publication contract fixture\n")
	sourceID := testcheck.Must(artifact.IdentifyBytes(artifact.KindFile, source))(t)
	sourcePath, reportPath := filepath.Join(dir, "source.py"), filepath.Join(dir, "capture.json")
	testcheck.NoError(t, os.WriteFile(sourcePath, source, 0o600))
	capture := syntheticTransducerCapture(t, election, sourceID.DigestHex())
	capture.CaptureSHA256 = sourceID.DigestHex()
	capture.TensorsSHA256, capture.TensorCount = tensorID.DigestHex(), 1
	writeReport := func(c transducerCapture) {
		testutil.WriteJSON(t, reportPath, c)
	}
	writeReport(capture)
	golden := testcheck.Must(PublishTransducerCapture(t.Context(), store, reportPath, sourcePath, tensorPath))(t)
	if _, err := artifact.RequireTypedContent(t.Context(), store, golden); err != nil {
		t.Fatal(err)
	}
	again, err := PublishTransducerCapture(t.Context(), store, reportPath, sourcePath, tensorPath)
	if err != nil || again != golden {
		t.Fatalf("replay=%s: %v", again, err)
	}
	for _, tc := range []struct {
		name   string
		change func(*transducerCapture)
	}{
		{"invalid revision", func(c *transducerCapture) { c.Revision = strings.Repeat("z", 40) }},
		{"parent traversal", func(c *transducerCapture) { c.Dataset.Path = "../fixture" }},
		{"drive path", func(c *transducerCapture) { c.Files = map[string]string{"C:/fixture": sourceID.DigestHex()} }},
		{"missing runtime", func(c *transducerCapture) { c.Runtime.Tokenizers = "" }},
		{"nonfinite", func(c *transducerCapture) { c.Nonfinite = map[string]int{"joint": 1} }},
		{"component mismatch", func(c *transducerCapture) { c.Files = map[string]string{"wrong": sourceID.DigestHex()} }},
		{"tensor count", func(c *transducerCapture) { c.TensorCount++ }},
		{"tensor identity", func(c *transducerCapture) { c.TensorsSHA256 = sourceID.DigestHex() }},
		{"source identity", func(c *transducerCapture) { c.CaptureSHA256 = tensorID.DigestHex() }},
	} {
		t.Run(tc.name, func(t *testing.T) {
			candidate := capture
			tc.change(&candidate)
			writeReport(candidate)
			if _, err := PublishTransducerCapture(t.Context(), store, reportPath, sourcePath, tensorPath); err == nil {
				t.Fatal("invalid capture admitted")
			}
		})
	}
	ctx, cancel := context.WithCancelCause(t.Context())
	cancel(nil)
	if _, err := PublishTransducerCapture(ctx, store, "absent", sourcePath, tensorPath); !errors.Is(err, context.Canceled) {
		t.Fatalf("pre-cancelled publication: %v", err)
	}
	if _, err := PublishTransducerCapture(nil, store, reportPath, sourcePath, tensorPath); err == nil {
		t.Fatal("nil context admitted")
	}
	if _, err := PublishTransducerCapture(t.Context(), nil, reportPath, sourcePath, tensorPath); err == nil {
		t.Fatal("nil repository admitted")
	}
}

// syntheticTransducerCapture is a complete transducer capture the reference software made of election's model, every
// digest it names but its tensors' and its capture source's being digest. It stands for a record, not for any
// recording's numbers.
func syntheticTransducerCapture(t *testing.T, election Election, digest string) transducerCapture {
	t.Helper()
	var capture transducerCapture
	testcheck.NoError(t, json.Unmarshal([]byte(`{"version":1,"fixture":"synthetic","reference":"text","samples":1,"sample_rate":16000,"first_chunk_frames":1,"following_chunk_frames":1,"dataset":{"path":"clean/test/fixture.parquet"},"runtime":{"python":"fixture","torch":"fixture","transformers":"fixture","librosa":"fixture","tokenizers":"fixture","threads":1,"device":"cpu","attention":"sdpa"},"captures":{"offline":{"chunks":[{"frames":1}],"steps":[0],"wall_ns":1,"text":"text"},"streaming":{"chunks":[{"frames":1}],"steps":[0],"wall_ns":1,"text":"text"}}}`), &capture))
	capture.Model = election.Model.ID
	capture.Revision, capture.License = election.ModelSource.Commit, election.License.SPDX
	capture.AudioSHA256, capture.Dataset.SHA256 = digest, digest
	capture.Files = make(map[string]string)
	for _, component := range election.Model.Components {
		capture.Files[component.Name] = component.Artifact.DigestHex()
	}
	capture.Runtime.Sources = map[string]string{"reference.py": digest}
	return capture
}

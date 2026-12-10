package plan

import (
	"os"
	"path/filepath"
	"testing"
	"time"

	"overgo/internal/testcheck"
)

// TestDataDigestTracksExternalDataChangesOnly verifies that DataDigest changes, and IsDataRead holds the path, when a
// file a test reads from the data root changes: its models, datasets, references, checkpoints, libraries and runtimes,
// and the records and readings beside its store. What runs write, scratch, scorecards, experiments and the store, and
// what no reader reads changes neither: the Video Effects runtime, clip-runtimes.json and upscale-reading.json had been
// held by no pass that read them (SQA-734).
func TestDataDigestTracksExternalDataChangesOnly(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	modelFile := filepath.Join(root, "models", "demo", "weights.bin")
	testcheck.NoError(t, os.MkdirAll(filepath.Dir(modelFile), 0o755))
	testcheck.NoError(t, os.WriteFile(modelFile, []byte("abcd"), 0o600))

	first := testcheck.Must(DataDigest(root))(t)
	if first == "" {
		t.Fatal("DataDigest returned empty string for populated data root")
	}
	second := testcheck.Must(DataDigest(root))(t)
	if second != first {
		t.Fatalf("DataDigest unstable: %q != %q", second, first)
	}

	// What runs write, and what nothing reads (a store file whose reader is gone, a folder of copies no test opens),
	// must not invalidate recorded passes.
	for _, written := range []string{
		"scratch/tmp.bin",
		"scorecards/scorecard.json",
		"experiments/run/log.json",
		"overgodb-store/location-roots.json",
		"fixtures/attn_layer_golden.json",
	} {
		testcheck.WriteTextFile(t, root, written, "written")
		if after := testcheck.Must(DataDigest(root))(t); after != first {
			t.Errorf("DataDigest changed after %s was written: %q != %q", written, after, first)
		}
		if IsDataRead(root, filepath.Join(root, filepath.FromSlash(written))) {
			t.Errorf("IsDataRead holds %s, which no test's pass depends on", written)
		}
	}

	// Changing an external model file's size or modtime must invalidate the digest.
	testcheck.NoError(t, os.WriteFile(modelFile, []byte("abcdef"), 0o600))
	later := time.Now().Add(2 * time.Second)
	testcheck.NoError(t, os.Chtimes(modelFile, later, later))
	afterEdit := testcheck.Must(DataDigest(root))(t)
	if afterEdit == first {
		t.Fatalf("DataDigest did not change after external model file changed: %q", afterEdit)
	}

	// Each input a test reads, added and then changed, invalidates the digest, and a read of it is held.
	previous := afterEdit
	for _, read := range []string{
		"models/demo/config.json",
		"datasets/clips/one.mp4",
		"references/fixtures/golden.json",
		"checkpoints/run/step.safetensors",
		"libraries/libcudnn.so.9",
		"runtimes/nvidia-vfx-0.1.0.1/libVideoFX.so",
		"clip-runtimes.json",
		"upscale-reading.json",
		"transcription_policy.json",
	} {
		for _, content := range []string{"first", "second"} {
			testcheck.WriteTextFile(t, root, read, content)
			if after := testcheck.Must(DataDigest(root))(t); after == previous {
				t.Errorf("DataDigest did not change after %s was written %q", read, content)
			} else {
				previous = after
			}
		}
		if !IsDataRead(root, filepath.Join(root, filepath.FromSlash(read))) {
			t.Errorf("IsDataRead does not hold %s, which a test's pass depends on", read)
		}
	}

	// Missing/empty base yields empty digest without error.
	if got := testcheck.Must(DataDigest(""))(t); got != "" {
		t.Fatalf("DataDigest(\"\") = %q, want empty", got)
	}
	if got := testcheck.Must(DataDigest(filepath.Join(root, "nonexistent")))(t); got != "" {
		t.Fatalf("DataDigest(nonexistent) = %q, want empty", got)
	}
}

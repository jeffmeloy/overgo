package plan

import (
	"os"
	"path/filepath"
	"testing"
	"time"

	"overgo/internal/testcheck"
)

// TestDataDigestTracksExternalDataChangesOnly verifies that DataDigest changes
// when files under models/datasets/references/checkpoints/fixtures change size
// or mtime and stays stable when scratch or scorecard files are written.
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

	// Mutable runtime directories must not invalidate recorded passes.
	scratchFile := filepath.Join(root, "scratch", "tmp.bin")
	scorecardFile := filepath.Join(root, "scorecards", "scorecard.json")
	testcheck.NoError(t, os.MkdirAll(filepath.Dir(scratchFile), 0o755))
	testcheck.NoError(t, os.MkdirAll(filepath.Dir(scorecardFile), 0o755))
	testcheck.NoError(t, os.WriteFile(scratchFile, []byte("scratch"), 0o600))
	testcheck.NoError(t, os.WriteFile(scorecardFile, []byte("{}"), 0o600))
	afterScratch := testcheck.Must(DataDigest(root))(t)
	if afterScratch != first {
		t.Fatalf("DataDigest changed after scratch/scorecard write: %q != %q", afterScratch, first)
	}

	// Changing an external model file's size or modtime must invalidate the digest.
	testcheck.NoError(t, os.WriteFile(modelFile, []byte("abcdef"), 0o600))
	later := time.Now().Add(2 * time.Second)
	testcheck.NoError(t, os.Chtimes(modelFile, later, later))
	afterEdit := testcheck.Must(DataDigest(root))(t)
	if afterEdit == first {
		t.Fatalf("DataDigest did not change after external model file changed: %q", afterEdit)
	}

	// Missing/empty base yields empty digest without error.
	if got := testcheck.Must(DataDigest(""))(t); got != "" {
		t.Fatalf("DataDigest(\"\") = %q, want empty", got)
	}
	if got := testcheck.Must(DataDigest(filepath.Join(root, "nonexistent")))(t); got != "" {
		t.Fatalf("DataDigest(nonexistent) = %q, want empty", got)
	}
}

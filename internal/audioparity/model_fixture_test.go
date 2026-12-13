//go:build modeltest

package audioparity

import (
	"encoding/hex"
	"overgo/internal/safetensors"
	"overgo/internal/speechrecognitiontest"
	"overgo/internal/testcheck"
	"path/filepath"
	"testing"
)

// loadASRModel opens the election's model where its registration names its folder, read by name and held to the files
// the election binds: it had been located through the store.
func loadASRModel(t *testing.T, election Election) (string, *safetensors.Source) {
	t.Helper()
	modelRoot := speechrecognitiontest.ModelDirectory(t, election.Model.ID)
	weights := testcheck.Must(safetensors.OpenSource(modelRoot))(t)
	t.Cleanup(func() { _ = weights.Close() })
	digests := testcheck.Must(weights.ShardDigests())(t)
	weightCount := 0
	for _, file := range election.Files {
		if file.Role == "weights" {
			matched := false
			for _, digest := range digests {
				if digest.Name == file.Path && hex.EncodeToString(digest.Digest[:]) == file.Artifact.DigestHex() && digest.Size == file.Bytes {
					matched = true
				}
			}
			if !matched {
				t.Fatalf("weight shard differs: %s", file.Path)
			}
			weightCount++
		} else if file.Role == "tokenizer" || file.Role == "configuration" || file.Role == "preprocessor" {
			verifyASRFile(t, filepath.Join(modelRoot, filepath.FromSlash(file.Path)), file.Artifact, file.Bytes)
		}
	}
	if weightCount == 0 || weightCount != len(digests) {
		t.Fatal("unexpected or missing weight shard")
	}
	return modelRoot, weights
}

//go:build modeltest

package repoanalysis

import (
	"encoding/json"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/testcheck"
)

// TestAGoldenOriginIsItsDataProducer holds each record of test data to a way back that makes its bytes again
// (oracle-origin, SQA-451).
func TestAGoldenOriginIsItsDataProducer(t *testing.T) {
	t.Parallel()
	repo := filepath.Join("..", "..")
	read := func(path string, target any) {
		t.Helper()
		testcheck.NoError(t, json.Unmarshal(testcheck.Must(os.ReadFile(filepath.Join(repo, filepath.FromSlash(path))))(t), target))
	}
	var origins testDataOrigins
	read("docs/verification/test-data-origins.json", &origins)
	var kept goldensKeptManifest
	read("docs/verification/goldens-kept.json", &kept)
	digests := map[string]string{}
	for _, golden := range kept.Goldens {
		digests[golden.Name] = golden.SHA256
	}
	references := testcheck.Must(dataroot.Resolve())(t).References()
	for _, record := range origins.Records {
		ids := artifactIDs(testcheck.Must(os.ReadFile(filepath.Join(repo, filepath.FromSlash(record.Path))))(t))
		var producers []string
		for _, id := range ids {
			if id.Kind() == artifact.KindFile {
				producers = append(producers, id.DigestHex())
			}
		}
		if record.Golden != "" && len(producers) > 0 && !slices.Contains(producers, digests[record.Golden]) {
			t.Errorf("%s is re-made by %s, kept at %.12s, which is none of the producers its data names (%d); declare its bytes kept instead",
				record.Path, record.Golden, digests[record.Golden], len(producers))
		}
		if record.Kept == nil {
			continue
		}
		for _, id := range ids {
			if id.Kind() != artifact.KindTensorSet {
				continue
			}
			name, held := record.Kept.Files[id.String()]
			if !held {
				t.Errorf("%s names %s, which it keeps nowhere", record.Path, id)
				continue
			}
			path := filepath.Join(references, filepath.FromSlash(record.Kept.Folder), filepath.FromSlash(name))
			if got := testcheck.Must(artifact.IdentifyFile(artifact.KindFile, path))(t); got.DigestHex() != id.DigestHex() {
				t.Errorf("%s keeps %s at %s, whose bytes hash %.12s", record.Path, id, path, got.DigestHex())
			}
		}
	}
}

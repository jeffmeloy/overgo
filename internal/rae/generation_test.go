package rae

import (
	"path/filepath"
	"testing"

	"overgo/internal/jsonfile"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
	"overgo/internal/torchrng"
)

// generationReference is fixtures/rae/generation.json: seeded noise, a class
// and a grid, and the image the reference sampled and decoded from them.
type generationReference struct {
	Source     string          `json:"source"`
	Commit     string          `json:"reference_commit"`
	Generator  string          `json:"generator_sha256"`
	Checkpoint string          `json:"checkpoint"`
	Decoder    string          `json:"decoder"`
	Statistics string          `json:"statistics"`
	Seed       int             `json:"seed"`
	Label      int             `json:"label"`
	Steps      int             `json:"steps"`
	Noise      referenceTensor `json:"noise"`
	Image      referenceTensor `json:"image"`
}

// TestSeededNoiseMatchesReference draws the generation golden's seed as the
// reference's CPU torch generator does and holds every value to the noise
// the reference sampled from.
func TestSeededNoiseMatchesReference(t *testing.T) {
	t.Parallel()
	fixtures := filepath.Join(testutil.RepoRoot(t), "fixtures", "rae")
	var reference generationReference
	testcheck.NoError(t, jsonfile.DecodeStrict(filepath.Join("..", "..", filepath.FromSlash("fixtures/rae/generation.json")), &reference))
	want := loadReference(t, fixtures, reference.Noise)
	got := testcheck.Must(torchrng.CPUNormal(int64(reference.Seed), len(want)))(t)
	worst, scale := compareReference(t, got, want)
	t.Logf("max |drawn - reference| = %.3g against a largest reference value of %.3g", worst, scale)
	if worst > 1e-6*scale {
		t.Fatalf("seeded noise differs from the reference by up to %.3g", worst)
	}
	if _, err := torchrng.CPUNormal(int64(reference.Seed), 0); err == nil {
		t.Fatal("an empty noise draw was accepted")
	}
}

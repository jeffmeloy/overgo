// Package speechrecognitiontest owns the captured small-encoder consumer fixture.
package speechrecognitiontest

import (
	"math"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataset"
	"overgo/internal/hfrepo"
	"overgo/internal/modelartifact"
	"overgo/internal/modelrecipe"
	"overgo/internal/recipe"
	"overgo/internal/speechrecognition"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// Fixture binds a real small encoder and its explicit test admission policy.
type Fixture struct {
	Definition recipe.Definition
	Policy     dataset.AudioInspectionPolicy
}

// PublishModel registers an existing model directory and exact execution profile.
// Source weights remain in place; the shared fixture owner publishes identities.
func PublishModel(t *testing.T, store artifact.Repository, directory string, profile speechrecognition.ExecutionProfile) recipe.Definition {
	t.Helper()
	hf, err := hfrepo.Open(directory)
	testcheck.NoError(t, err)
	inventory, err := modelartifact.FromHFRepository(hf)
	if closeErr := hf.Close(); err != nil || closeErr != nil {
		t.Fatalf("inventory: %v, close: %v", err, closeErr)
	}
	commit := func(batch artifact.Batch, err error) {
		t.Helper()
		testcheck.NoError(t, err)
		if _, err := artifact.CommitBatch(t.Context(), store, batch); err != nil {
			t.Fatal(err)
		}
	}
	commit(inventory.Batch("transcription-fixture/model/" + inventory.Manifest.ID.String()))
	definition, contract, err := modelrecipe.CompileTranscription(inventory, profile.ID, uint64(profile.Frontend.SampleRate), profile.Frontend.Geometry)
	testcheck.NoError(t, err)
	profileContent := testcheck.Must(profile.Content())(t)
	commit(artifact.NewDocumentBatch("transcription-fixture/profile/"+profile.ID.String(), []artifact.Content{profileContent}, nil, nil))
	contractContent := testcheck.Must(contract.Content())(t)
	commit(artifact.NewDocumentBatch("transcription-fixture/contract/"+contract.ID.String(), []artifact.Content{contractContent}, contract.Lineage(), nil))
	if _, _, err := modelrecipe.PublishCandidate(t.Context(), store, "transcription-fixture/recipe/"+definition.ID.String(), definition); err != nil {
		t.Fatal(err)
	}
	return definition
}

// Wave returns deterministic PCM for the fixture's speech or silent control.
func Wave(t *testing.T, silent bool) ([]byte, uint64) {
	t.Helper()
	samples := make([]int16, 128)
	if !silent {
		for i := range samples {
			samples[i] = int16(8192 * math.Sin(2*math.Pi*float64(i)/16))
		}
	}
	return testutil.MonoPCM16WAV(16000, samples), uint64(len(samples))
}

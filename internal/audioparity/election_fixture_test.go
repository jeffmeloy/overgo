package audioparity

import (
	"os"
	"path/filepath"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/testcheck"
)

// qualificationElection is the Granite Speech 5 election the tests publish and read, as testdata keeps it.
func qualificationElection(t *testing.T) Election {
	t.Helper()
	encoded := testcheck.Must(os.ReadFile(filepath.Join("testdata", "granite_speech_5_election.json")))(t)
	return testcheck.Must(NormalizeElection(encoded))(t)
}

// Content returns the canonical election document, which only tests publish since validate -parity audio-oracle went
// (delete-dead-code/unset-validate-flags).
func (e Election) Content() (artifact.Content, error) {
	return electionCodec().Content(e)
}

// Batch compiles the complete external artifact and evidence graph for atomic publication.
func (e Election) Batch(key string) (artifact.Batch, error) {
	content, err := e.Content()
	if err != nil {
		return artifact.Batch{}, err
	}
	descriptors := make([]artifact.Descriptor, 0, len(e.Files)+len(e.Observations)+1)
	parents := make([]artifact.ID, 0, len(e.Files)+len(e.Observations)+2)
	parents = append(parents, e.Model.ID)
	for _, file := range e.Files {
		descriptors = append(descriptors, artifact.Descriptor{
			ID: file.Artifact, Size: file.Bytes, MediaType: file.MediaType,
		})
		parents = append(parents, file.Artifact)
	}
	descriptors = append(descriptors, artifact.Descriptor{
		ID: e.Dataset.Artifact, Size: e.Dataset.Bytes, MediaType: e.Dataset.MediaType,
	})
	parents = append(parents, e.Dataset.Artifact)
	for _, observation := range e.Observations {
		descriptors = append(descriptors, artifact.Descriptor{
			ID: observation.Audio, Size: observation.AudioBytes, MediaType: "audio/flac",
		})
		parents = append(parents, observation.Audio)
	}
	batch, err := artifact.NewDocumentBatch(
		key,
		[]artifact.Content{content},
		artifact.UniqueDependencyLineage(e.ID, parents...),
		[]artifact.AliasBinding{{Name: FirstOfflineASRAlias, Target: e.ID}},
	)
	if err != nil {
		return artifact.Batch{}, err
	}
	batch.Artifacts = descriptors
	batch.Manifests = []artifact.Manifest{e.Model}
	if err := batch.Validate(); err != nil {
		return artifact.Batch{}, err
	}
	return batch, nil
}

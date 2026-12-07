//go:build modeltest

package audioparity

import (
	"path/filepath"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/modelartifact"
	"overgo/internal/modelrecipe"
	"overgo/internal/recipe"
	"overgo/internal/recipecontract"
	"overgo/internal/speechrecognition"
	"overgo/internal/testcheck"
)

// publishTranscriptionBase binds the same real model and processor for training,
// segmented recognition and serving fixtures, without running a training step.
func (p *audioPublication) publishTranscriptionBase(t *testing.T, fixture ctcTrainingFixture) (recipe.Definition, speechrecognition.ExecutionProfile) {
	t.Helper()
	modelRoot := fixture.modelRoot
	if p.store != nil {
		roots := p.store.DataRoots()
		if _, err := artifact.CanonicalManagedLocation(roots, fixture.election.Model.ID, artifact.LocationDirectory, modelRoot); err != nil {
			modelRoot = stageDirInRoot(t, filepath.Join(roots.Models, filepath.Base(modelRoot)), modelRoot)
		}
	}
	inventory, err := modelartifact.FromHFPath(modelRoot)
	if err != nil || inventory.Manifest.ID != fixture.election.Model.ID {
		t.Fatalf("base inventory: %v", err)
	}
	batch, err := inventory.Batch("adapter/base")
	p.commit(t, batch, err)
	profile := testcheck.Must(speechrecognition.NewExecutionProfile(speechrecognition.ExecutionProfile{Frontend: fixture.frontend, Grouping: fixture.grouping, Encoder: fixture.declaration, BlankToken: fixture.blank, Language: "en"}))(t)
	profileContent := testcheck.Must(profile.Content())(t)
	batch, err = artifact.NewDocumentBatch("adapter/profile", []artifact.Content{profileContent}, nil, nil)
	p.commit(t, batch, err)
	contract := testcheck.Must(modelrecipe.NewAudioContract(recipecontract.AudioFormat{SampleRate: uint64(fixture.frontend.SampleRate), Channels: 1, Encoding: "pcm-f32le"}, fixture.frontend.Geometry, artifact.ID{}, artifact.ID{}))(t)
	contractContent := testcheck.Must(contract.Content())(t)
	batch, err = artifact.NewDocumentBatch("adapter/contract", []artifact.Content{contractContent}, contract.Lineage(), nil)
	p.commit(t, batch, err)
	var tokenizerID artifact.ID
	for _, component := range inventory.Manifest.Components {
		if component.Role == artifact.ComponentTokenizer && component.Name == "tokenizer.json" {
			tokenizerID = component.Artifact
		}
	}
	base := testcheck.Must(modelrecipe.TranscriptionDefinition(inventory.Manifest.ID, contract.ID, profile.ID, tokenizerID, inventory.TensorInventory.ID))(t)
	if _, _, err := modelrecipe.PublishCandidate(t.Context(), p.store, "adapter/base-recipe", base); err != nil {
		t.Fatal(err)
	}

	return base, profile
}

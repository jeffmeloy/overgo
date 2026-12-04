package controllertrain

import (
	"fmt"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/recipe"
	"overgo/internal/testcheck"
	"overgo/internal/workflowrecipe"
)

func (c Corpus) Split() artifact.ID { return c.split }

func (c Corpus) PublicationBatch(key string) (artifact.Batch, error) {
	return artifact.NewDocumentBatch(key,
		[]artifact.Content{c.content, c.splitContent},
		[]artifact.Lineage{{Child: c.split, Parent: c.dataset, Relation: artifact.RelationDerivedFrom}}, nil,
	)
}

func TestCorpusRequiresExternalGroupAndTypedModule(t *testing.T) {
	spec := fixtureCorpusSpec()
	corpus := testcheck.Must(Compile(spec))(t)
	batch, err := corpus.PublicationBatch("controller/test-corpus")
	if err != nil || batch.Validate() != nil || corpus.Dataset().Kind() != artifact.KindDataset || corpus.Split().Kind() != artifact.KindDatasetShard {
		t.Fatalf("compiled corpus = (%s, %s, %v)", corpus.Dataset(), corpus.Split(), err)
	}
	leaked := fixtureCorpusSpec()
	leaked.Holdout[0].Group = leaked.Train[0].Group
	if _, err := Compile(leaked); err == nil {
		t.Fatal("controller corpus accepted cross-holdout group")
	}
	mismatch := fixtureCorpusSpec()
	mismatch.Train[1].Action.Module = workflowrecipe.ModuleProjectAudio
	if _, err := Compile(mismatch); err == nil {
		t.Fatal("controller corpus accepted modality/module mismatch")
	}
}

func fixtureCorpusSpec() Spec {
	actions := []Action{
		{ScopeComponent, recipe.TaskGeneration, ModalityText, workflowrecipe.ModuleGenerate},
		{ScopeComponent, recipe.TaskProjection, ModalityImage, workflowrecipe.ModuleProjectImage},
		{ScopeComponent, recipe.TaskProjection, ModalityAudio, workflowrecipe.ModuleProjectAudio},
		{ScopeComponent, recipe.TaskProjection, ModalityVideo, workflowrecipe.ModuleProjectVideo},
		{ScopeWorkflow, recipe.TaskTraining, ModalityText, workflowrecipe.ModuleBatchDataset},
		{ScopeWorkflow, recipe.TaskTraining, ModalityImage, workflowrecipe.ModuleBatchDataset},
		{ScopeWorkflow, recipe.TaskTraining, ModalityAudio, workflowrecipe.ModuleBatchDataset},
		{ScopeWorkflow, recipe.TaskTraining, ModalityVideo, workflowrecipe.ModuleBatchDataset},
	}
	train, holdout := make([]Record, len(actions)), make([]Record, len(actions))
	for index, action := range actions {
		source := GitSource{Commit: "0123456789abcdef0123456789abcdef01234567", Path: "internal/workflowrecipe/catalog.go"}
		prompt := fmt.Sprintf("route action %d", index)
		train[index] = Record{ID: fmt.Sprintf("train-%d", index), Group: fmt.Sprintf("train-%d", index), Source: source, Prompt: prompt, Action: action}
		holdout[index] = Record{ID: fmt.Sprintf("holdout-%d", index), Group: fmt.Sprintf("holdout-%d", index), Source: source, Prompt: prompt, Action: action}
	}
	return Spec{Train: train, Holdout: holdout}
}

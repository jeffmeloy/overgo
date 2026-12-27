//go:build cudatest

package controllertrain

import (
	"fmt"
	"os/exec"
	"sort"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/overgodb"
	"overgo/internal/recipe"
	"overgo/internal/scratchmodel"
	"overgo/internal/scratchmodeltest"
	"overgo/internal/testcheck"
	"overgo/internal/trainingprogram"
	"overgo/internal/workflowrecipe"
)

func TestDescendantBeatsParent(t *testing.T) {
	commit := controllerSourceCommit(t)
	verifyControllerSources(t, commit)
	corpus := testcheck.Must(Compile(Spec{
		Train: controllerRecords(commit, false), Holdout: controllerRecords(commit, true),
	}))(t)
	const steps = 800
	runs := make([]SeedRun, 3)
	profile := scratchmodeltest.Profile(t)
	for index, seed := range []int64{17, 29, 43} {
		construction := testcheck.Must(scratchmodel.Compile(scratchmodel.CorpusFacts{Documents: corpus.TrainingDocuments(), Seed: seed, Steps: steps}, profile))(t)
		train := construction.Split().Train
		reads := 0
		runs[index] = testcheck.Must(TrainSeed(corpus, construction, trainingprogram.BuiltinOptimizerPolicy(), steps, func(doc string) error {
			if doc != train[reads%len(train)] {
				return fmt.Errorf("wrong controller document on read %d", reads)
			}
			reads++
			return nil
		}))(t)
		if reads != steps {
			t.Fatalf("%d controller reads for %d steps", reads, steps)
		}
		t.Logf("seed %d: loss %.6f -> %.6f; action %.3f -> %.3f; modality %.3f -> %.3f",
			seed, runs[index].Evidence.Initial.Loss, runs[index].Evidence.Final.Loss,
			runs[index].Evidence.Initial.ActionAccuracy, runs[index].Evidence.Final.ActionAccuracy,
			runs[index].Evidence.Initial.ModalityAccuracy, runs[index].Evidence.Final.ModalityAccuracy)
		if !(runs[index].Evidence.Final.Loss < runs[index].Evidence.Initial.Loss) {
			t.Fatalf("seed %d did not reduce held-out loss: %.6f -> %.6f", seed, runs[index].Evidence.Initial.Loss, runs[index].Evidence.Final.Loss)
		}
		if runs[index].Evidence.Final.ActionAccuracy < runs[index].Evidence.Initial.ActionAccuracy {
			t.Fatalf("seed %d regressed action accuracy: %.3f -> %.3f", seed, runs[index].Evidence.Initial.ActionAccuracy, runs[index].Evidence.Final.ActionAccuracy)
		}
	}
	publishControllerEvidence(t, corpus, runs)
}

func controllerRecords(commit string, holdout bool) []Record {
	actions := []struct {
		prompt string
		action Action
	}{
		{"component text generate", Action{Scope: ScopeComponent, Task: recipe.TaskGeneration, Modality: ModalityText, Module: workflowrecipe.ModuleGenerate}},
		{"component image project", Action{Scope: ScopeComponent, Task: recipe.TaskProjection, Modality: ModalityImage, Module: workflowrecipe.ModuleProjectImage}},
		{"component audio project", Action{Scope: ScopeComponent, Task: recipe.TaskProjection, Modality: ModalityAudio, Module: workflowrecipe.ModuleProjectAudio}},
		{"component video project", Action{Scope: ScopeComponent, Task: recipe.TaskProjection, Modality: ModalityVideo, Module: workflowrecipe.ModuleProjectVideo}},
		{"workflow text train", Action{Scope: ScopeWorkflow, Task: recipe.TaskTraining, Modality: ModalityText, Module: workflowrecipe.ModuleBatchDataset}},
		{"workflow image train", Action{Scope: ScopeWorkflow, Task: recipe.TaskTraining, Modality: ModalityImage, Module: workflowrecipe.ModuleBatchDataset}},
		{"workflow audio train", Action{Scope: ScopeWorkflow, Task: recipe.TaskTraining, Modality: ModalityAudio, Module: workflowrecipe.ModuleBatchDataset}},
		{"workflow video train", Action{Scope: ScopeWorkflow, Task: recipe.TaskTraining, Modality: ModalityVideo, Module: workflowrecipe.ModuleBatchDataset}},
	}
	records := make([]Record, 0, len(actions)*10)
	for actionIndex, item := range actions {
		count := 10
		if holdout {
			count = 1
		}
		for variant := range count {
			caseNumber := variant
			split := "train"
			if holdout {
				caseNumber, split = 90+actionIndex, "holdout"
			}
			records = append(records, Record{
				ID:     fmt.Sprintf("%s-%02d-%02d", split, actionIndex, variant),
				Group:  fmt.Sprintf("%s-action-%02d", split, actionIndex),
				Source: GitSource{Commit: commit, Path: "internal/workflowrecipe/catalog.go"},
				Prompt: fmt.Sprintf("%s case %02d", item.prompt, caseNumber), Action: item.action,
			})
		}
	}
	return records
}

func controllerSourceCommit(t *testing.T) string {
	t.Helper()
	for _, revision := range []string{"MERGE_HEAD", "HEAD"} {
		command := exec.Command("git", "rev-parse", "--verify", revision)
		command.Dir = "../.."
		output, err := command.Output()
		if err == nil {
			return strings.TrimSpace(string(output))
		}
	}
	t.Fatal("Git source commit is unavailable")
	return ""
}

func verifyControllerSources(t *testing.T, commit string) {
	t.Helper()
	command := exec.Command("git", "show", commit+":internal/workflowrecipe/catalog.go")
	command.Dir = "../.."
	output := testcheck.Must(command.Output())(t)
	for _, module := range []recipe.ModuleID{
		workflowrecipe.ModuleGenerate, workflowrecipe.ModuleProjectImage,
		workflowrecipe.ModuleProjectAudio, workflowrecipe.ModuleProjectVideo,
		workflowrecipe.ModuleBatchDataset,
	} {
		if !strings.Contains(string(output), string(module)) {
			t.Fatalf("Git source lacks controller action module %q", module)
		}
	}
}

func publishControllerEvidence(t *testing.T, corpus Corpus, runs []SeedRun) {
	t.Helper()
	ctx := t.Context()
	store := testcheck.Must(overgodb.Open(t.TempDir()))(t)
	defer store.Close()
	batch := testcheck.Must(corpus.PublicationBatch("controller/corpus"))(t)
	if _, err := store.Commit(ctx, batch); err != nil {
		t.Fatal(err)
	}
	descriptors := map[artifact.ID]artifact.Descriptor{}
	for _, run := range runs {
		for _, id := range []artifact.ID{run.Recipe, run.ScratchDataset, run.ScratchSplit, run.InitialModel, run.Evidence.Model} {
			descriptors[id] = artifact.Descriptor{ID: id}
		}
	}
	facts := make([]artifact.Descriptor, 0, len(descriptors))
	for _, descriptor := range descriptors {
		facts = append(facts, descriptor)
	}
	sort.Slice(facts, func(i, j int) bool { return facts[i].ID.String() < facts[j].ID.String() })
	if _, err := store.Commit(ctx, artifact.Batch{Key: "controller/facts", Artifacts: facts}); err != nil {
		t.Fatal(err)
	}
	for index, run := range runs {
		for _, value := range []struct {
			suffix      string
			runBatch    func(string) (artifact.Batch, error)
			evalContent func() (artifact.Content, error)
			evalLineage func() []artifact.Lineage
		}{
			{"initial", run.InitialRun.Batch, run.InitialEvaluation.Content, run.InitialEvaluation.Lineage},
			{"final", run.Run.Batch, run.Evaluation.Content, run.Evaluation.Lineage},
		} {
			runBatch := testcheck.Must(value.runBatch(fmt.Sprintf("controller/seed-%d/%s/run", index, value.suffix)))(t)
			if _, err := store.Commit(ctx, runBatch); err != nil {
				t.Fatal(err)
			}
			evalContent := testcheck.Must(value.evalContent())(t)
			evaluationBatch := testcheck.Must(artifact.NewDocumentBatch(fmt.Sprintf("controller/seed-%d/%s/evaluation", index, value.suffix), []artifact.Content{evalContent}, value.evalLineage(), nil))(t)
			if _, err := store.Commit(ctx, evaluationBatch); err != nil {
				t.Fatal(err)
			}
		}
	}
}

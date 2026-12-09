package main

import (
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
	"overgo/internal/trainingworkflow"
)

// fixtureCommit is the commit a fixture verification ran at.
const fixtureCommit = "0123456789abcdef0123456789abcdef01234567"

// TestAStrandedProofNamesItsRecovery holds a training proof whose recipe no route grounds to a refusal that says which
// recipe it is and how it is freed (SQA-519): MOSS's recipe of 2026-11-25 read its pictures' manifest alone, its route
// now identifies the pictures too, and the proof at efa59bd59 was refused under a label Wan's proof also bears, with no
// word of the recipe or of the route run that activates its replacement.
func TestAStrandedProofNamesItsRecovery(t *testing.T) {
	t.Parallel()
	stranded := ModelValidation{
		Model: testutil.ArtifactID(t, artifact.KindModel, "moss"), Validation: trainingProof, Recipe: testutil.ArtifactID(t, artifact.KindRecipe, "moss"),
		Location: "C:/models/MOSS/vae/diffusion_pytorch_model.safetensors", Directory: "C:/models/MOSS",
	}
	_, err := trainingRun(stranded, t.TempDir())
	for _, said := range []string{"no cmd/train route grounds", stranded.Recipe.String(), stranded.Directory, "a run of that route over it activates the recipe the next proof selects"} {
		if err == nil || !strings.Contains(err.Error(), said) {
			t.Errorf("a stranded proof is refused with %v; want it to say %q", err, said)
		}
	}
}

// TestATrainingProofRunsFromItsRecordedCommand holds a training proof to the command its checkpoint's run recorded,
// whatever its model or modality: the route and its arguments, without the run's own output folder and step count,
// bounded to the proof's steps and published to the acquisition's folder; a bool among them, -proof, takes no argument
// after it (SQA-715). Proofs had routed by the objective's kind,
// and the caption projector's checkpoints of vision-bridge-9b, trained by a route whose inputs are chosen by hand,
// refused the Linux baseline's preflight (2026-12-09).
func TestATrainingProofRunsFromItsRecordedCommand(t *testing.T) {
	t.Parallel()
	folder := t.TempDir()
	testcheck.NoError(t, trainingworkflow.RecordCommand(folder, trainingworkflow.RecordedCommand{Route: "caption-projector",
		Args: []string{"-proof", "-capture", "/data/capture.json", "-steps", "450", "-out=" + folder, "-batch", "8", "-host"}}))
	cell := ModelValidation{
		Model: testutil.ArtifactID(t, artifact.KindModel, "bridge"), Validation: trainingProof, Recipe: testutil.ArtifactID(t, artifact.KindRecipe, "bridge"),
		Location: filepath.Join(folder, "model.safetensors"),
	}
	want := []string{"run", "./cmd/train", "-route", "caption-projector", "-capture", "/data/capture.json", "-batch", "8", "-host",
		"-proof", "-steps", routeSteps, "-out", "checkpoint"}
	if got := testcheck.Must(trainingRun(cell, t.TempDir()))(t); !slices.Equal(got, want) {
		t.Fatalf("the proof of a recorded run is %q; want %q", got, want)
	}
}

// TestAProofTheTableChoseRunsFromItsRecordNext holds a training proof that passed to recording, beside its checkpoint,
// the command it ran, where the checkpoint's run recorded none, so its next proof runs from the record alone: the
// dense workflow's run, which names no route, and a route's, each without its output folder, step count and -proof.
// The route table and the objectives' aliases had chosen every such proof, and stay until each trained checkpoint
// carries a record (one-training-machinery/recorded-command); a recorded command is kept as its run wrote it.
func TestAProofTheTableChoseRunsFromItsRecordNext(t *testing.T) {
	t.Parallel()
	for name, ran := range map[string][]string{
		"the dense workflow": {"run", "./cmd/train", "-proof", "-dataset", denseGrounding, "-steps", denseSteps, "-seq", denseSequence, "-max-wall", "10m", "-freeze-lexical", "-out", "/scratch/checkpoint", "-model", "/models/dense", "-recipe", "recipe:sha256:00"},
		"a route":            {"run", "./cmd/train", "-route", "mot", "-proof", "-binding", "rxbrain", "-steps", routeSteps, "-max-wall", "30m", "-out", "/scratch/checkpoint", "-model", "/models/mot"},
	} {
		folder := t.TempDir()
		cell := ModelValidation{Model: testutil.ArtifactID(t, artifact.KindModel, name), Validation: trainingProof, Location: filepath.Join(folder, "model.safetensors")}
		testcheck.NoError(t, recordProof(cell, ran))
		want := slices.Concat(withoutFlags(ran, []string{"out", "steps"}, []string{"proof"}), []string{"-proof", "-steps", routeSteps, "-out", "checkpoint"})
		if got := testcheck.Must(trainingRun(cell, t.TempDir()))(t); !slices.Equal(got, want) {
			t.Errorf("%s's next proof is %q; want %q", name, got, want)
		}
		testcheck.NoError(t, recordProof(cell, []string{"run", "./cmd/train", "-route", "other"}))
		if got := testcheck.Must(trainingRun(cell, t.TempDir()))(t); !slices.Equal(got, want) {
			t.Errorf("%s's record was written again: its next proof is %q; want %q", name, got, want)
		}
	}
}

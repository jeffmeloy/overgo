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

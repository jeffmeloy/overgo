package main

import (
	"slices"
	"testing"

	"overgo/internal/runrecord"
	"overgo/internal/testcheck"
	"overgo/internal/trainingworkflow"
)

// TestATrainingProofIsFrozenFromItsLoadFiles holds a restoration control's freeze to the load its cell runs
// (loadListing): a training proof's files are named by its own command given -load-files and its trials start partly
// resident, as a training load drops none of them, where a serving cell's are named by recipe load-files and its trials
// start from a drop; any other command is refused (restoration-controls/tabfm-load). A training proof had been refused
// a control, as no command named its load's files.
func TestATrainingProofIsFrozenFromItsLoadFiles(t *testing.T) {
	t.Parallel()
	recorded := trainingworkflow.RecordedCommand{Route: "tabular", Args: []string{"-objective", "objective.tables", "-model", "/models/tabfm"}}
	proof := ModelValidation{Validation: trainingProof, Recorded: &recorded}
	name, args, _, err := cellCommand(proof, "")
	testcheck.NoError(t, err)
	listing, start, _, err := loadListing(proof, name, args)
	if want := append(slices.Clone(args), "-load-files"); err != nil || !slices.Equal(listing, want) || start != runrecord.LoadStartResident {
		t.Errorf("a training proof's load is listed by go %q from a %q start (%v); want go %q from a %q start", listing, start, err, want, runrecord.LoadStartResident)
	}
	measure := []string{"run", "./cmd/recipe", "measure", "-task", "speech", "-model", "/models/speech"}
	listing, start, _, err = loadListing(ModelValidation{Validation: servingValidation}, "go", measure)
	if want := []string{"run", "./cmd/recipe", "load-files", "-task", "speech", "-model", "/models/speech"}; err != nil || !slices.Equal(listing, want) || start != runrecord.LoadStartDropped {
		t.Errorf("a serving cell's load is listed by go %q from a %q start (%v); want go %q from a %q start", listing, start, err, want, runrecord.LoadStartDropped)
	}
	if listing, _, _, err := loadListing(ModelValidation{Validation: projectionProof}, "go", []string{"run", "./cmd/recipe", "verify", "-task", "projection"}); err == nil {
		t.Errorf("a projection proof's command was listed by go %q; want it refused, as it times no load a control decides", listing)
	}
}

//go:build cudatest

package main

import (
	"fmt"
	"path/filepath"
	"slices"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/controllertrain"
	"overgo/internal/jsonfile"
	"overgo/internal/overgodbtest"
	"overgo/internal/scratchmodel"
	"overgo/internal/scratchmodeltest"
	"overgo/internal/testcheck"
	"overgo/internal/trainingdata/trainingdatatest"
	"overgo/internal/trainingprogram"
)

// TestControllerRoutePublishesCheckpoint trains a scratch controller on the
// device from a small controller corpus through the controller route, and
// holds the route to publishing it as a checkpoint recorded in the store
// that starts from the scratch construction the corpus derives.
func TestControllerRoutePublishesCheckpoint(t *testing.T) {
	// Serial: requireRoutePublishesIn sets the data root for the device run.
	spec := controllerCorpusSpec()
	path := filepath.Join(t.TempDir(), "corpus.json")
	testcheck.NoError(t, jsonfile.Write(path, spec, 0o600))
	const seed = 17
	roots := newRouteDataRoot(t)
	corpus := testcheck.Must(controllertrain.Compile(spec))(t)
	construction := testcheck.Must(scratchmodel.Compile(scratchmodel.CorpusFacts{Documents: corpus.TrainingDocuments(), Seed: seed, Steps: routeTestSteps}, scratchmodeltest.Profile(t)))(t)
	store := overgodbtest.Create(t, roots.store)
	trainingdatatest.Source(t, store, construction.Dataset())
	testcheck.NoError(t, store.Close())
	checkpoint, _ := requireRoutePublishesIn(t, roots, "controller", "-corpus", path, "-seed", fmt.Sprint(seed))
	scratch := construction.Authority()
	if checkpoint.Model != scratch.InitializedModel() || checkpoint.Dataset != scratch.Dataset() || checkpoint.Split != scratch.Split() ||
		checkpoint.Program != construction.Program().ID() ||
		!slices.Contains(checkpoint.Lineage, trainingprogram.LineageParent{Artifact: scratch.ID(), Relation: artifact.RelationDependsOn}) {
		t.Fatalf("checkpoint of %s over %s/%s under %s with lineage %v, want scratch construction %s's model %s over %s/%s under %s",
			checkpoint.Model, checkpoint.Dataset, checkpoint.Split, checkpoint.Program, checkpoint.Lineage,
			scratch.ID(), scratch.InitializedModel(), scratch.Dataset(), scratch.Split(), construction.Program().ID())
	}
}

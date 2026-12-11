// Package runrecordtest records in a test's store what a measurement run records, for the tests of what is read from it.
package runrecordtest

import (
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/overgodb"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
	"overgo/internal/testcheck"
)

// ServingAttempts commits to store the models, the environment and the recipe served, as the authorities a serving
// attempt names, and returns attempt, which commits one inference attempt of a model on that recipe in that
// environment, as a measurement records it, and returns its identity: one that succeeded and timed its load, started
// after every attempt before it, so a scorecard reads a serving cell from it and a record of a contended reading can
// set it aside (scorecard.SetAsideContended).
func ServingAttempts(t testing.TB, store *overgodb.Store, served, environment artifact.ID, models ...artifact.ID) (attempt func(model artifact.ID) artifact.ID) {
	t.Helper()
	authorities := []artifact.Descriptor{{ID: served}, {ID: environment}}
	for _, model := range models {
		authorities = append(authorities, artifact.Descriptor{ID: model})
	}
	testcheck.Must(store.Commit(t.Context(), artifact.Batch{Key: "serving-attempts/authorities", Artifacts: authorities}))(t)
	started := int64(0)
	return func(model artifact.ID) artifact.ID {
		t.Helper()
		started++
		observation := testcheck.Must(runrecord.NewServingObservation(runrecord.ServingObservation{
			Model: model, Recipe: served, Environment: environment, Task: recipe.TaskInference, Outcome: runrecord.OutcomeSucceeded,
			StartedUnixNS: started, MeasuredNS: uint64(time.Millisecond), Phases: []runrecord.PhaseMetric{{Phase: runrecord.PhaseLoad, DurationNS: uint64(time.Millisecond)}},
		}))(t)
		testcheck.Must(store.Commit(t.Context(), testcheck.Must(observation.Batch("serving-attempts/"+observation.ID.String()))(t)))(t)
		return observation.ID
	}
}

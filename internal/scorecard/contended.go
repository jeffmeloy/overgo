package scorecard

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"sync"

	"overgo/internal/artifact"
	"overgo/internal/overgodb"
	"overgo/internal/runrecord"
)

// contendedMediaType and contendedSchema identify the record of a serving
// attempt that was measured beside other work.
const (
	contendedMediaType = "application/vnd.overgo.contended-reading+json"
	contendedSchema    = "overgo/contended-reading/v1"
)

// contendedReading says that a serving attempt was measured while the work it
// names ran on the same machine. The scorecard reads nothing from an attempt
// such a record depends on, so the cell keeps the times its earlier attempts
// gave it.
type contendedReading struct {
	Version   uint16      `json:"version"`
	Attempt   artifact.ID `json:"attempt"`
	Competing []string    `json:"competing"`
	ID        artifact.ID `json:"-"`
}

var contendedCodec = sync.OnceValue(func() artifact.DocumentCodec[contendedReading] {
	return artifact.JSONDocumentCodec(
		"contended reading", artifact.KindEvidence, contendedMediaType, contendedSchema,
		func(value *contendedReading) error {
			if value == nil || value.Version != artifact.InitialDocumentVersion || value.Attempt.Kind() != artifact.KindEvidence ||
				len(value.Competing) == 0 || slices.Contains(value.Competing, "") {
				return errors.New("scorecard: invalid contended reading")
			}
			return nil
		},
		func(value contendedReading) artifact.ID { return value.ID },
		func(value *contendedReading, id artifact.ID) { value.ID = id },
	)
})

// SetAsideContended excludes timing only from the named successful attempts.
// Failed attempts remain counted. All records are read and validated before
// exclusions are published; replay uses the same immutable record identities.
func SetAsideContended(ctx context.Context, store *overgodb.Store, attempts []artifact.ID, competing []string) (int, error) {
	return setAsideAttempts(ctx, store, attempts, competing, false)
}

// SetAsideCaptured sets aside every attempt a covered run of a cell's command published, failed or not (cmd/validate's
// capture of what the cell executes): its binary counted every block it ran, so no reading, failure or attempt count of
// the cell is its.
func SetAsideCaptured(ctx context.Context, store *overgodb.Store, attempts []artifact.ID) (int, error) {
	return setAsideAttempts(ctx, store, attempts, []string{"a covered run reading what the cell executes"}, true)
}

// setAsideAttempts records each attempt as read beside competing, a failed one only where failed says so.
func setAsideAttempts(ctx context.Context, store *overgodb.Store, attempts []artifact.ID, competing []string, failed bool) (int, error) {
	if err := store.Refresh(ctx); err != nil {
		return 0, err
	}
	var batches []artifact.Batch
	for _, attempt := range attempts {
		observation, err := runrecord.RequireServingObservation(ctx, store, attempt)
		if err != nil {
			return 0, err
		}
		if observation.Outcome != runrecord.OutcomeSucceeded && !failed {
			continue
		}
		reading, err := contendedCodec().New(contendedReading{Version: artifact.InitialDocumentVersion, Attempt: attempt, Competing: slices.Clone(competing)})
		if err != nil {
			return 0, err
		}
		batch, err := contendedCodec().Batch("scorecard/contended/"+reading.ID.String(), reading, []artifact.Lineage{{Child: reading.ID, Parent: attempt, Relation: artifact.RelationDependsOn}}, nil)
		if err != nil {
			return 0, err
		}
		batches = append(batches, batch)
	}
	for recorded, batch := range batches {
		if _, err := artifact.Publish(ctx, store, batch); err != nil {
			return recorded, err
		}
	}
	return len(batches), nil
}

// ContendedSiblings are the observations a contended attempt's measurement published after it, and the work the
// attempt's record of a contended reading names, which they were measured beside too.
type ContendedSiblings struct {
	Attempt      artifact.ID
	Competing    []string
	Observations []artifact.ID
}

// SetAsideSiblings sets aside, as SetAsideContended does, the observations each attempt's measurement published after
// it, under the work each record of a contended reading of the attempt names, and returns them. A measurement that
// handed off its first attempt alone had them left live (SQA-739): its longer prompts and its warm request, each timed
// again on the model it had loaded (runrecord.ServingObservation.SessionReused, which only an inference measurement
// records). They are the observations of the attempt's model, recipe, environment, commit and policy that reused its
// session and started once it had ended, introduced after it and before the next attempt of its recipe that timed a
// load, which began another measurement. Every record is read before any is written: it refuses an attempt that timed
// no load, one no contended reading names and one whose measurement published no such observation. Replay records
// nothing new.
func SetAsideSiblings(ctx context.Context, store *overgodb.Store, attempts []artifact.ID) ([]ContendedSiblings, error) {
	if err := store.Refresh(ctx); err != nil {
		return nil, err
	}
	var found []ContendedSiblings
	measured := map[artifact.ID]runrecord.ServingObservation{}
	for _, attempt := range attempts {
		observation, err := runrecord.RequireServingObservation(ctx, store, attempt)
		if err != nil {
			return nil, err
		}
		if !timedLoad(observation) {
			return nil, fmt.Errorf("scorecard: %s timed no load, so it began no measurement", attempt)
		}
		readings, err := contendedReadings(ctx, store, attempt)
		if err != nil {
			return nil, err
		}
		if len(readings) == 0 {
			return nil, fmt.Errorf("scorecard: no record says %s was measured beside other work", attempt)
		}
		measured[attempt] = observation
		for _, reading := range readings {
			found = append(found, ContendedSiblings{Attempt: attempt, Competing: reading.Competing})
		}
	}
	siblings, err := measurementSiblings(ctx, store, measured)
	if err != nil {
		return nil, err
	}
	for index := range found {
		found[index].Observations = siblings[found[index].Attempt]
		if len(found[index].Observations) == 0 {
			return nil, fmt.Errorf("scorecard: no observation %s's measurement published after it is found", found[index].Attempt)
		}
	}
	for _, aside := range found {
		if _, err := SetAsideContended(ctx, store, aside.Observations, aside.Competing); err != nil {
			return nil, err
		}
	}
	return found, nil
}

// timedLoad says the observation timed a load of its model: it is the first attempt of a measurement.
func timedLoad(observation runrecord.ServingObservation) bool {
	return slices.ContainsFunc(observation.Phases, func(phase runrecord.PhaseMetric) bool { return phase.Phase == runrecord.PhaseLoad })
}

// contendedReadings are the records of a contended reading that depend on the attempt.
func contendedReadings(ctx context.Context, store *overgodb.Store, attempt artifact.ID) ([]contendedReading, error) {
	children, err := store.Children(ctx, attempt)
	if err != nil {
		return nil, err
	}
	var readings []contendedReading
	for _, edge := range children {
		if edge.Relation != artifact.RelationDependsOn {
			continue
		}
		child, found, err := store.Artifact(ctx, edge.Child)
		if err != nil {
			return nil, err
		}
		if !found || child.Schema != contendedSchema {
			continue
		}
		reading, err := contendedCodec().Require(ctx, store, edge.Child)
		if err != nil {
			return nil, err
		}
		readings = append(readings, reading)
	}
	return readings, nil
}

// measurementSiblings reads the serving observations once, in the order the store introduced them, and gives each
// measured attempt the observations its measurement published after it (SetAsideSiblings).
func measurementSiblings(ctx context.Context, store *overgodb.Store, measured map[artifact.ID]runrecord.ServingObservation) (map[artifact.ID][]artifact.ID, error) {
	siblings := map[artifact.ID][]artifact.ID{}
	// reading is, for each recipe, the measured attempt whose measurement the observations introduced since belong to.
	reading := map[artifact.ID]artifact.ID{}
	_, err := overgodb.VisitDecodedDocuments(ctx, store, overgodb.DocumentQuery{
		Contracts: []artifact.DocumentContract{{
			Kind: artifact.KindEvidence, MediaType: runrecord.ServingObservationMediaType, Schema: runrecord.ServingObservationSchema,
		}},
		Order: overgodb.DocumentOldestFirst,
	}, runrecord.ParseServingObservation, func(view overgodb.DocumentView, observation runrecord.ServingObservation) error {
		id := view.Content.Descriptor.ID
		if _, ok := measured[id]; ok {
			reading[observation.Recipe] = id
			return nil
		}
		attempt, ok := reading[observation.Recipe]
		if !ok {
			return nil
		}
		if timedLoad(observation) {
			delete(reading, observation.Recipe)
			return nil
		}
		first := measured[attempt]
		if observation.SessionReused && observation.Model == first.Model && observation.Environment == first.Environment &&
			observation.CodeCommit == first.CodeCommit && observation.Policy == first.Policy &&
			observation.StartedUnixNS >= first.StartedUnixNS+int64(first.MeasuredNS) {
			siblings[attempt] = append(siblings[attempt], id)
		}
		return nil
	})
	return siblings, err
}

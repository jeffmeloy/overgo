package scorecard

import (
	"context"

	"overgo/internal/artifact"
	"overgo/internal/overgodb"
	"overgo/internal/runrecord"
)

// onMachine is the environments a scorecard reads its readings from, by their records' ids: every one the store holds that
// names the machine it is built for. A reading another machine took, or one whose environment the store cannot name,
// stands in no cell, so no record carries another machine's number beside its own (linux-baseline/one-environment).
type onMachine map[artifact.ID]bool

// environmentsOf is every environment the store holds that names machine.
func environmentsOf(ctx context.Context, store *overgodb.Store, machine runrecord.Machine) (onMachine, error) {
	environments := onMachine{}
	_, err := overgodb.VisitDecodedDocuments(ctx, store, overgodb.DocumentQuery{
		Contracts: []artifact.DocumentContract{{
			Kind: artifact.KindEvidence, MediaType: runrecord.EnvironmentMediaType, Schema: runrecord.EnvironmentSchema,
		}},
		Order: overgodb.DocumentOldestFirst,
	}, runrecord.ParseEnvironment, func(_ overgodb.DocumentView, environment runrecord.Environment) error {
		if environment.Machine() == machine {
			environments[environment.ID] = true
		}
		return nil
	})
	return environments, err
}

// holds says an environment is one of the machine's: the readers keep only the readings it holds, before each keeps
// the newest (evaluation.LatestEvidence, evaluation.TranscriptionQualities).
func (environments onMachine) holds(environment artifact.ID) bool { return environments[environment] }

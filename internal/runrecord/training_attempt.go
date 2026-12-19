package runrecord

import (
	"context"
	"errors"
	"fmt"
	"path/filepath"
	"slices"
	"strings"
	"sync"

	"overgo/internal/artifact"
)

const (
	// TrainingAttemptMediaType identifies training attempt documents.
	TrainingAttemptMediaType = "application/vnd.overgo.training-attempt+json"
	// TrainingAttemptSchema identifies the training attempt contract.
	TrainingAttemptSchema = "overgo/training-attempt/v1"
	// TrainingAttemptAliasRoot scopes the one attempt of each training target.
	TrainingAttemptAliasRoot = "training/attempt/"
)

// TrainingAttempt is the one start a store holds of an approved run at a declared training target: written before the
// run is launched, so a start that crashed is as much the target's attempt as one that ended. It binds what was
// approved and what was run: the target by its gap's key, the plan row that approves it, the model and objective, the
// run's exact arguments with its budget and seed among them, the new directory it writes, the system and commit it
// ran on, and the process that started it, whose life says a run without a verdict is still going.
//
// The attempt is closed once: EndTrainingAttempt puts the same facts with the time its run was found over in the
// start's place, and a session begun after that time is no part of it.
type TrainingAttempt struct {
	Version       uint16      `json:"version"`
	Target        string      `json:"target"`
	Approval      string      `json:"approval"`
	Model         artifact.ID `json:"model"`
	Objective     artifact.ID `json:"objective"`
	Arguments     []string    `json:"arguments"`
	Output        string      `json:"output"`
	OS            string      `json:"os"`
	CodeCommit    string      `json:"code_commit"`
	Process       int         `json:"process"`
	ProcessStart  int64       `json:"process_start,omitzero"`
	StartedUnixNS int64       `json:"started_unix_ns"`
	EndedUnixNS   int64       `json:"ended_unix_ns,omitzero"`
	ID            artifact.ID `json:"-"`
}

// SingleLine says text names something on one line of a record: not empty, not padded and without a line break.
func SingleLine(text string) bool {
	return text != "" && text == strings.TrimSpace(text) && !strings.ContainsAny(text, "\r\n")
}

var trainingAttemptCodec = sync.OnceValue(func() artifact.DocumentCodec[TrainingAttempt] {
	return artifact.JSONDocumentCodec(
		"training attempt", artifact.KindEvidence, TrainingAttemptMediaType, TrainingAttemptSchema,
		func(value *TrainingAttempt) error {
			if value == nil || value.Version != artifact.InitialDocumentVersion || !SingleLine(value.Target) || !SingleLine(value.Approval) ||
				value.Model.Kind() != artifact.KindModel || !value.Objective.Valid() || len(value.Arguments) == 0 || slices.Contains(value.Arguments, "") ||
				!filepath.IsAbs(value.Output) || !SingleLine(value.OS) || !validCodeCommit(value.CodeCommit) || value.Process <= 0 || value.StartedUnixNS <= 0 ||
				value.EndedUnixNS != 0 && value.EndedUnixNS < value.StartedUnixNS {
				return errors.New("run record: invalid training attempt")
			}
			return nil
		},
		func(value TrainingAttempt) artifact.ID { return value.ID },
		func(value *TrainingAttempt, id artifact.ID) { value.ID = id },
	)
})

// ErrTrainingAttemptStarted says a target's one attempt is already in the store: a second start is refused.
var ErrTrainingAttemptStarted = errors.New("run record: the training target's one attempt was already started")

// BeginTrainingAttempt records attempt as its target's one start and returns it identified. The target's name is bound
// for the first time or not at all, so of two starts, in one process or two, before a crash or after it, one is kept
// and the other gets ErrTrainingAttemptStarted.
func BeginTrainingAttempt(ctx context.Context, repository artifact.Repository, attempt TrainingAttempt) (TrainingAttempt, error) {
	if attempt.EndedUnixNS != 0 {
		return TrainingAttempt{}, errors.New("run record: a training attempt begins unended")
	}
	identified, err := trainingAttemptCodec().NewInitial(attempt)
	if err != nil {
		return TrainingAttempt{}, err
	}
	if _, started, err := ResolveTrainingAttempt(ctx, repository, identified.Target); err != nil {
		return TrainingAttempt{}, err
	} else if started {
		return TrainingAttempt{}, ErrTrainingAttemptStarted
	}
	batch, err := trainingAttemptCodec().Batch(
		TrainingAttemptAliasRoot+identified.Target, identified, nil,
		[]artifact.AliasBinding{artifact.AliasMoveFrom(TrainingAttemptAliasRoot+identified.Target, identified.ID, nil)},
	)
	if err != nil {
		return TrainingAttempt{}, err
	}
	if _, err := artifact.CommitBatch(ctx, repository, batch); err != nil {
		_, started, resolveErr := ResolveTrainingAttempt(ctx, repository, identified.Target)
		if resolveErr != nil || !started {
			return TrainingAttempt{}, errors.Join(err, resolveErr)
		}
		// Another start bound the name between the reading and the commit.
		return TrainingAttempt{}, fmt.Errorf("%w: %w", ErrTrainingAttemptStarted, err)
	}
	return identified, nil
}

// EndTrainingAttempt closes the target's attempt at ended, the time its run was found over, and returns it closed: the
// closed record takes the start's place under the target's name, the one move the name ever makes. An attempt
// already closed is returned as it was closed, its time unchanged.
func EndTrainingAttempt(ctx context.Context, repository artifact.Repository, target string, ended int64) (TrainingAttempt, error) {
	attempt, started, err := ResolveTrainingAttempt(ctx, repository, target)
	if err != nil {
		return TrainingAttempt{}, err
	}
	if !started {
		return TrainingAttempt{}, fmt.Errorf("run record: no attempt was started for training target %s", target)
	}
	if attempt.EndedUnixNS != 0 {
		return attempt, nil
	}
	closed := attempt
	closed.EndedUnixNS = ended
	if closed, err = trainingAttemptCodec().NewInitial(closed); err != nil {
		return TrainingAttempt{}, err
	}
	batch, err := trainingAttemptCodec().Batch(
		TrainingAttemptAliasRoot+target+"/ended", closed, []artifact.Lineage{{Child: closed.ID, Parent: attempt.ID, Relation: artifact.RelationDependsOn}},
		[]artifact.AliasBinding{artifact.AliasMoveFrom(TrainingAttemptAliasRoot+target, closed.ID, &attempt.ID)},
	)
	if err != nil {
		return TrainingAttempt{}, err
	}
	if _, err := artifact.CommitBatch(ctx, repository, batch); err != nil {
		current, _, resolveErr := ResolveTrainingAttempt(ctx, repository, target)
		if resolveErr != nil || current.EndedUnixNS == 0 {
			return TrainingAttempt{}, errors.Join(err, resolveErr)
		}
		// Another reader closed it between the reading and the commit: its closing stands.
		return current, nil
	}
	return closed, nil
}

// ResolveTrainingAttempt returns the one attempt recorded for a training target, by its gap's key.
func ResolveTrainingAttempt(ctx context.Context, reader artifact.Reader, target string) (TrainingAttempt, bool, error) {
	return trainingAttemptCodec().Resolve(ctx, reader, TrainingAttemptAliasRoot+target)
}

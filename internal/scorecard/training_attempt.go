package scorecard

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"strconv"
	"strings"

	"overgo/internal/artifact"
	"overgo/internal/evaluation"
	"overgo/internal/overgodb"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
)

// AttemptOutcome is how a training target's one approved attempt stands.
type AttemptOutcome string

const (
	// AttemptRunning is an attempt no verdict has judged whose starting process lives.
	AttemptRunning AttemptOutcome = "running"
	// AttemptMet is an attempt whose verdict is a supported gain of at least the target's.
	AttemptMet AttemptOutcome = "met"
	// AttemptShortfall is an attempt whose verdict gains less than the target asks, or loses.
	AttemptShortfall AttemptOutcome = "shortfall"
	// AttemptInconclusive is an attempt whose verdict gains what the target asks on cases that do not support it, or
	// cannot be read.
	AttemptInconclusive AttemptOutcome = "inconclusive"
	// AttemptFailed is an attempt that ended, its starting process gone, with no verdict: a run that failed, was
	// cancelled or crashed, or a start that launched nothing.
	AttemptFailed AttemptOutcome = "failed"
)

// TrainingAttemptReading is what the store holds of a declared target's one approved attempt (runrecord.TrainingAttempt): the
// attempt, how it stands, and the session of the verdict that judged it, where one did.
type TrainingAttemptReading struct {
	Target      string         `json:"target"`
	Attempt     artifact.ID    `json:"attempt"`
	Outcome     AttemptOutcome `json:"outcome"`
	Observation artifact.ID    `json:"observation,omitzero"`
}

// Spent says the attempt ended without meeting its target. The approval was for one attempt, so the target stays
// unmet, no run is asked for it again, and no later verdict closes it.
func (reading TrainingAttemptReading) Spent() bool {
	return reading.Outcome == AttemptShortfall || reading.Outcome == AttemptInconclusive || reading.Outcome == AttemptFailed
}

// Receipt names the attempt and its outcome for the retirement of its row.
func (reading TrainingAttemptReading) Receipt() string {
	receipt := fmt.Sprintf("the one approved attempt %s is %s", reading.Attempt, reading.Outcome)
	if reading.Observation.Valid() {
		receipt += ", judged on its session " + reading.Observation.String()
	}
	return receipt
}

// DeclaredTrainingTargets are the targets the scorecard declares, each approved one attempt by its plan row.
func DeclaredTrainingTargets() []TrainingTarget { return slices.Clone(declaredTargets()) }

// GapKey is the key of the target's gap, which its plan row's check reads and its attempt is recorded under.
func (target TrainingTarget) GapKey() string { return target.key() }

// Arguments are the arguments of the one run the target declares, on the model directory and into the new directory
// given (Command).
func (target TrainingTarget) Arguments(model, output string) []string {
	return []string{
		"-objective", target.Alias, "-model", model, "-out", output, "-steps", strconv.Itoa(target.Steps), "-seq", strconv.Itoa(target.Sequence),
		"-order-seed", strconv.FormatUint(target.Order, 10), "-freeze-lexical", "-max-wall", target.MaxWall,
	}
}

// Command is the one run the target declares as a person types it: what its gap prints, and what the plan row that
// approves its attempt must hold word for word.
func (target TrainingTarget) Command(model, output string) string {
	return "go run ./cmd/train " + strings.Join(target.Arguments(model, output), " ")
}

// attemptVerdict is one held-out verdict as an attempt is judged by it: the session it judged, the model that session
// trained and when it started, and the base and trained models' summaries; unread is a verdict that cannot be
// reconstructed, which names no objective.
type attemptVerdict struct {
	started       int64
	model         artifact.ID
	observation   artifact.ID
	base, trained evaluation.EvalSummary
	unread        bool
}

// judge reads the attempt against the verdicts the store holds, newest first, and whether its starting process lives.
// The attempt's verdict is the oldest of a session that trained the target's model, on its objective, and started no
// earlier than the attempt and, once the attempt is closed (runrecord.EndTrainingAttempt), no later than its close: one
// start is recorded for a target, so a session begun after its run was found over is a run the approval did not cover
// and judges nothing. A closed attempt runs no longer, whatever process now bears its number.
func (target TrainingTarget) judge(attempt runrecord.TrainingAttempt, verdicts []attemptVerdict, running bool) TrainingAttemptReading {
	reading := TrainingAttemptReading{Target: target.key(), Attempt: attempt.ID, Outcome: AttemptFailed}
	if running && attempt.EndedUnixNS == 0 {
		reading.Outcome = AttemptRunning
	}
	for _, verdict := range verdicts {
		if verdict.started < attempt.StartedUnixNS || attempt.EndedUnixNS != 0 && verdict.started > attempt.EndedUnixNS || verdict.model != target.Model || !verdict.unread && verdict.trained.Objective != target.Objective {
			continue
		}
		reading.Observation, reading.Outcome = verdict.observation, AttemptInconclusive
		if verdict.unread {
			continue
		}
		_, base, _ := evaluation.HeadlineMetric(verdict.base.Metrics)
		switch cell := (heldoutRecord{summary: verdict.trained, base: &base}).cell(recipe.TaskTraining); {
		case !cell.Measured() || !target.reaches(cell):
			reading.Outcome = AttemptShortfall
		case cell.Supported:
			reading.Outcome = AttemptMet
		}
	}
	return reading
}

// ReadTrainingAttempt reads the target's one approved attempt from the store and judges it by the held-out verdicts
// the store holds (judge); found is false where no attempt was started. running says whether a process, by its id
// and start, lives (processcontrol.Running).
func ReadTrainingAttempt(ctx context.Context, store *overgodb.Store, target TrainingTarget, running func(process int, start int64) bool) (reading TrainingAttemptReading, found bool, err error) {
	attempt, found, err := runrecord.ResolveTrainingAttempt(ctx, store, target.key())
	if err != nil || !found {
		return TrainingAttemptReading{}, false, err
	}
	var verdicts []attemptVerdict
	// A verdict whose session cannot be read names no model and no time: nothing says it is the attempt's, and it
	// judges none. The attempt's own session is written by the run it started.
	judged := func(verdict attemptVerdict) error {
		session, err := runrecord.RequireServingObservation(ctx, store, verdict.observation)
		if err != nil {
			// A cancelled read is no such verdict: it stops the reading.
			if cause := context.Cause(ctx); cause != nil {
				return fmt.Errorf("%w: %w", cause, err)
			}
			return nil
		}
		verdict.started, verdict.model = session.StartedUnixNS, session.Model
		verdicts = append(verdicts, verdict)
		return nil
	}
	var cancelled error
	err = evaluation.VisitHeldoutVerdicts(ctx, store, func(observation artifact.ID, base, trained evaluation.EvalSummary) error {
		return judged(attemptVerdict{observation: observation, base: base, trained: trained})
	}, func(_, observation artifact.ID, _ error) {
		cancelled = errors.Join(cancelled, judged(attemptVerdict{observation: observation, unread: true}))
	})
	if err = errors.Join(err, cancelled); err != nil {
		return TrainingAttemptReading{}, true, fmt.Errorf("scorecard: the verdicts that judge training attempt %s: %w", attempt.ID, err)
	}
	return target.judge(attempt, verdicts, running(attempt.Process, attempt.ProcessStart)), true, nil
}

// readAttempts reads into each training row of a target's model how the target's one approved attempt stands, where
// one was started (ReadTrainingAttempt): what keeps a spent target a gap on the record (trainingGaps).
func readAttempts(ctx context.Context, store *overgodb.Store, rows []Row, targets []TrainingTarget, running func(process int, start int64) bool) error {
	for _, target := range targets {
		reading, started, err := ReadTrainingAttempt(ctx, store, target, running)
		if err != nil {
			return err
		}
		for index := range rows {
			if started && rows[index].Model == target.Model && rows[index].Task == recipe.TaskTraining {
				rows[index].Attempt = &reading
			}
		}
	}
	return nil
}

package trainingworkflow

import (
	"context"
	"crypto/rand"
	"errors"
	"fmt"
	"slices"

	"overgo/internal/artifact"
	"overgo/internal/evaluation"
	"overgo/internal/overgodb"
	"overgo/internal/processcontrol"
	"overgo/internal/runrecord"
	"overgo/internal/trainingprogram"
)

type suiteConfirmation struct {
	evaluation.SuiteConfirmation
	attempt runrecord.TrainingAttempt
}

func readSuiteTarget(ctx context.Context, reader artifact.Reader, objective trainingprogram.ObjectiveDocument, model artifact.ID) (suiteConfirmation, error) {
	target, err := evaluation.ReadSuiteTarget(ctx, reader, objective, handoffValue(ctx, evaluation.TrainingTargetEnvironment) != "")
	c := suiteConfirmation{SuiteConfirmation: target}
	if err != nil || !c.Grant.Valid() {
		return c, err
	}
	if err := c.authorize(ctx, reader, model, objective.ID); err != nil {
		return suiteConfirmation{}, err
	}
	_, err = c.CheckBalance(ctx, reader, c.attempt.ID, nil)
	return c, err
}

func (c *suiteConfirmation) authorize(ctx context.Context, reader artifact.Reader, model, objective artifact.ID) error {
	target := handoffValue(ctx, evaluation.TrainingTargetEnvironment)
	named, given := ctx.Value(commandKey{}).(func() RunCommand)
	if target == "" || !given {
		return errors.New("training target: no approved attempt")
	}
	command := named()
	attempt, found, err := runrecord.ResolveTrainingAttempt(ctx, reader, target)
	if err != nil {
		return err
	}
	revision, err := executableCodeCommit(ctx)
	if err != nil || !found || attempt.EndedUnixNS != 0 || attempt.Model != model || attempt.Objective != objective ||
		attempt.Target != target || attempt.CodeCommit != revision || !processcontrol.Running(attempt.Process, attempt.ProcessStart) ||
		command.Proof || !slices.Equal(command.Command.Args, attempt.Arguments) || c.attempt.ID.Valid() && c.attempt.ID != attempt.ID {
		return errors.Join(err, errors.New("training target: stale attempt authorization"))
	}
	alias, ok := command.Command.Flag("objective")
	if !ok {
		return errors.New("training target: attempt names no objective alias")
	}
	if bound, found, err := reader.ResolveAlias(ctx, alias); err != nil || !found || bound != objective {
		return errors.Join(err, errors.New("training target: stale objective alias"))
	}
	c.attempt = attempt
	return nil
}

// Refresh mutable authority after the base pass and again before the first
// candidate answer. Only the second check spends the confirmation.
func (c suiteConfirmation) confirm(ctx context.Context, store *overgodb.Store, candidate *artifact.ID) (uint64, error) {
	if err := store.Refresh(ctx); err != nil {
		return 0, err
	}
	reader := store.ReadAtHead()
	if err := c.authorize(ctx, reader, c.attempt.Model, c.attempt.Objective); err != nil {
		return 0, err
	}
	spent, err := c.CheckBalance(ctx, reader, c.attempt.ID, candidate)
	if err != nil || candidate == nil {
		return spent, err
	}
	charge, err := runrecord.NewBudgetCharge(c.Grant, 1, c.attempt.ID, candidate.String())
	if err != nil {
		return 0, err
	}
	// A replay of the same batch key succeeds even on a stale head. Give
	// competing readers distinct keys so only one gets permission to read.
	batch, err := charge.Batch("training/confirmation/" + rand.Text())
	if err != nil {
		return 0, err
	}
	head, _ := reader.Head()
	batch.ExpectedHead = &head
	if _, err := artifact.CommitBatch(ctx, store, batch); err != nil {
		return 0, fmt.Errorf("training target: confirmation not charged: %w", err)
	}
	return spent + 1, nil
}

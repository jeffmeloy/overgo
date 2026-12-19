package main

import (
	"context"
	"errors"
	"fmt"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/jsonfile"
	"overgo/internal/overgodb"
	"overgo/internal/pilot"
)

// researchDeclaration is one arm of the file -admit-research reads: its declaration and, where it was measured, the
// premise it rests on, which is stored as the arm's and takes the place of any the declaration names.
type researchDeclaration struct {
	Arm     pilot.ResearchArm      `json:"arm"`
	Premise *pilot.ResearchPremise `json:"premise,omitzero"`
}

// admitResearch screens the arms the declaration file at path names against the store, on the host, and prints each
// verdict with the admission an admitted arm launches under. No model runs and no card is taken; an arm left pending
// or denied is a verdict, not a failure of the command.
func admitResearch(ctx context.Context, repository, path string) error {
	var declared []researchDeclaration
	if err := jsonfile.DecodeStrict(dataroot.ReadPath(path), &declared); err != nil {
		return err
	}
	if len(declared) == 0 {
		return errors.New("evaluate: the declaration names no research arm")
	}
	store, err := overgodb.OpenContext(ctx, repository)
	if err != nil {
		return err
	}
	screen := func() error {
		for _, declaration := range declared {
			arm := declaration.Arm
			if declaration.Premise != nil {
				premise, err := pilot.PublishResearchPremise(ctx, store, *declaration.Premise)
				if err != nil {
					return fmt.Errorf("evaluate: research arm %q: %w", arm.Name, err)
				}
				arm.Premise = premise.ID
			}
			admission, err := pilot.ScreenResearch(ctx, store, arm)
			if err != nil {
				return err
			}
			fmt.Printf("research arm %s %s as %s: %s\n", arm.Name, admission.Outcome, admission.ID, admission.Says)
		}
		return nil
	}
	return errors.Join(screen(), store.Close())
}

// launchResearch runs run as the device work of the admitted research arm whose admission is named, within the arm's
// cost ceiling: the admission is checked again against the store first (pilot.LaunchResearch), and an arm that is not
// admitted, or whose admission no longer stands, runs nothing. The ceiling is the arm's; the clock that ends the run
// is the limit the user set with -budget, which the caller applies, so a run with no limit, or one past the ceiling,
// is refused before it starts.
func launchResearch(ctx context.Context, repository, admission string, budget time.Duration, run func(context.Context) error) error {
	id, err := artifact.ParseID(admission)
	if err != nil || id.Kind() != artifact.KindEvidence {
		return fmt.Errorf("evaluate: -research names an admission ID, not %q", admission)
	}
	store, err := overgodb.OpenReadOnly(repository)
	if err != nil {
		return err
	}
	// The launch is taken here and run below: the store is read and closed before the run, which opens it for itself.
	var launch pilot.ResearchLaunch
	refused := pilot.LaunchResearch(ctx, store, id, func(_ context.Context, bound pilot.ResearchLaunch) error {
		launch = bound
		return nil
	})
	if err := errors.Join(refused, store.Close()); err != nil {
		return err
	}
	if budget <= 0 || budget > launch.Arm.Cap {
		return fmt.Errorf("evaluate: research arm %s runs under a -budget of at most its cost ceiling, %s, not %s", launch.Arm.Name, launch.Arm.Cap, budget)
	}
	fmt.Printf("research arm %s launched under admission %s, limit %s of its ceiling %s\n", launch.Arm.Name, launch.Admission, budget, launch.Arm.Cap)
	return run(ctx)
}

package main

import (
	"context"
	"errors"
	"fmt"
	"io"

	"overgo/internal/artifact"
	"overgo/internal/clioptions"
	"overgo/internal/dataroot"
	"overgo/internal/evaluation"
	"overgo/internal/inference"
	"overgo/internal/landing"
	"overgo/internal/modelcli"
	"overgo/internal/overgodb"
	"overgo/internal/recipe"
	"overgo/internal/remoteprovider"
	"overgo/internal/runrecord"
	"overgo/internal/scorecard"
)

// runFamilyMix uses the same served open as recipe measure, including any
// active draft. Its report is read-only, outside legacy benchmark claims.
func runFamilyMix(ctx context.Context, args []string, output, said io.Writer) error {
	if len(args) != 1 || args[0] == "" {
		return errors.New("usage: benchmark family-mix <model>")
	}
	if remoteprovider.IsRemoteLocation(args[0]) {
		return errors.New("benchmark: a hosted model has no local decode to measure")
	}
	var repository string
	var attempts []runrecord.ServingObservation
	var model artifact.ID
	reading, err := landing.Measuring(ctx, said, func() (err error) {
		roots, err := dataroot.Resolve()
		if err != nil {
			return err
		}
		repository = roots.Store
		commit, err := runrecord.ExecutableCodeCommit(".")
		if err != nil {
			return err
		}
		runner, err := modelcli.OpenServedRunner(ctx, roots.Store, roots.ResolveModelPath(args[0]), inference.OpenOptions{})
		if err != nil {
			return err
		}
		defer func() { err = errors.Join(err, runner.Close()) }()
		description, err := runner.RecipeRuntimeDescription(recipe.TaskInference)
		if err != nil {
			return err
		}
		model = runner.ModelID()
		attempts, err = evaluation.MeasureFamilyMix(ctx, roots.Store, runner, said)
		if err != nil {
			return err
		}
		if len(attempts) == 0 {
			return errors.New("benchmark: no registered text family request fits this model")
		}
		environment, err := runrecord.CurrentEnvironment("process", "go")
		if err != nil {
			return err
		}
		for i := range attempts {
			a := &attempts[i]
			a.Model, a.Recipe, a.Policy = model, description.Identity.Recipe, runner.RuntimePolicy().ID
			a.Environment, a.CodeCommit = environment.ID, commit
		}
		return nil
	})
	if err != nil {
		return err
	}
	if len(reading.Competing) != 0 {
		return fmt.Errorf("benchmark: cannot compare family requests measured alongside %v", reading.Competing)
	}
	store, err := overgodb.OpenReadOnly(repository)
	if err != nil {
		return err
	}
	rows, err := scorecard.CompareFamilyMix(ctx, store, attempts)
	if err = errors.Join(err, store.Close()); err != nil {
		return err
	}
	return clioptions.WritePrettyJSON(output, struct {
		Model     artifact.ID                  `json:"model"`
		Residency recipe.RealizedResidency     `json:"realized_residency"`
		Families  []scorecard.FamilyComparison `json:"families"`
	}{model, attempts[0].RealizedResidency, rows})
}

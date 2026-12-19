package main

import (
	"context"
	"errors"
	"fmt"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/discovery"
	"overgo/internal/jsonfile"
	"overgo/internal/mediacapability"
	"overgo/internal/modelcli"
	"overgo/internal/modelrecipe"
	"overgo/internal/overgodb"
	"overgo/internal/pilot"
	"overgo/internal/recipe"
	"overgo/internal/remoteprovider"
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

// researchBinding is what a manifest run as a research arm's device work says of itself beside what it runs: what it
// changes of its parent and the bounds it keeps. A launch compares both with the arm's declaration.
type researchBinding struct {
	Scope     []string              `json:"scope"`
	Protected []pilot.ResearchBound `json:"protected"`
}

// requestRecipe is the recipe the session of request opens, resolved in the store without loading a weight: the one the
// request names, or the active one of its task. A request whose session resolves its recipe another way, a composition
// or a hosted model, is refused: what it would run is not known before it runs.
func requestRecipe(ctx context.Context, store *overgodb.Store, request modelRequest) (artifact.ID, error) {
	task, capability := recipe.Task(request.Task), mediacapability.Catalog()[recipe.Task(request.Task)]
	switch {
	case request.Recipe != nil:
		return *request.Recipe, nil
	case request.Encoder != "" || request.Bridge != "" || remoteprovider.IsRemoteLocation(request.Path) || request.Task != "" && capability.Resolve == nil:
		return artifact.ID{}, fmt.Errorf("evaluate: the recipe %s runs under is not known before it runs", request.Path)
	case request.Task != "":
		source, err := discovery.Identified(ctx, store, request.Path, capability.Resolve)
		if err != nil {
			return artifact.ID{}, err
		}
		return activeRecipe(ctx, store, source.Inventory.Manifest.ID, task)
	}
	model, described, err := modelcli.ResolveModel(ctx, store, request.Path)
	if err != nil || request.Projector == "" {
		return described.Identity.Recipe, err
	}
	return activeRecipe(ctx, store, model, recipe.TaskProjection)
}

// activeRecipe is the active recipe of model for task, refused where none is.
func activeRecipe(ctx context.Context, store *overgodb.Store, model artifact.ID, task recipe.Task) (artifact.ID, error) {
	activation, active, err := modelrecipe.ActiveRecord(ctx, store, model, task)
	if err != nil || !active {
		return artifact.ID{}, errors.Join(err, fmt.Errorf("evaluate: %s has no active %s recipe", model, task))
	}
	return activation.Definition.ID, nil
}

// manifestRun reads what value would run as a research arm's device work, from the manifest and the suites it names
// alone: its one model's recipe, its commit, the input each case of its suites asks (pilot.ResearchInput), and what it
// says it changes and keeps. A manifest that says neither, runs more than one model or asks a derived family, whose
// cases the manifest does not name, is refused.
func manifestRun(ctx context.Context, store *overgodb.Store, value manifest, budget time.Duration, recipeOf func(context.Context, *overgodb.Store, modelRequest) (artifact.ID, error)) (pilot.ResearchRun, error) {
	if value.Research == nil || len(value.Models) != 1 || value.Models[0].Family != "" {
		return pilot.ResearchRun{}, errors.New("evaluate: a research arm's manifest says under research its scope and protected bounds, and names its one model and every suite it asks")
	}
	request := value.Models[0]
	parent, err := recipeOf(ctx, store, request)
	if err != nil {
		return pilot.ResearchRun{}, err
	}
	planned := pilot.ResearchRun{Parent: parent, Build: value.CodeCommit, Scope: value.Research.Scope, Protected: value.Research.Protected, Budget: budget}
	for _, path := range request.Suites {
		var suite struct {
			Cases []struct {
				Name string `json:"name"`
			} `json:"cases"`
		}
		if err := jsonfile.Decode(dataroot.ReadPath(path), &suite); err != nil {
			return pilot.ResearchRun{}, err
		}
		for _, asked := range suite.Cases {
			input, err := pilot.ResearchInput(asked.Name)
			if err != nil {
				return pilot.ResearchRun{}, fmt.Errorf("evaluate: suite %s: %w", path, err)
			}
			planned.Development = append(planned.Development, input)
		}
	}
	return planned, nil
}

// launchResearch runs run as the device work of the admitted research arm whose admission is named: what value would run
// is read first (manifestRun), and the admission is checked again against the store and held to it (pilot.LaunchResearch),
// so an arm that is not admitted, one whose admission no longer stands and a manifest that runs anything the admission
// does not bind run nothing. The ceiling is the arm's; the clock that ends the run is the limit the user set with
// -budget, which the caller applies.
func launchResearch(ctx context.Context, admission string, value manifest, budget time.Duration, recipeOf func(context.Context, *overgodb.Store, modelRequest) (artifact.ID, error), run func(context.Context) error) error {
	id, err := artifact.ParseID(admission)
	if err != nil || id.Kind() != artifact.KindEvidence {
		return errors.Join(err, fmt.Errorf("evaluate: -research names an admission ID, not %q", admission))
	}
	store, err := overgodb.OpenReadOnly(value.Repository)
	if err != nil {
		return err
	}
	// The launch is taken here and run below: the store is read and closed before the run, which opens it for itself.
	var launch pilot.ResearchLaunch
	planned, refused := manifestRun(ctx, store, value, budget, recipeOf)
	if refused == nil {
		refused = pilot.LaunchResearch(ctx, store, id, planned, func(_ context.Context, bound pilot.ResearchLaunch) error {
			launch = bound
			return nil
		})
	}
	if err := errors.Join(refused, store.Close()); err != nil {
		return err
	}
	fmt.Printf("research arm %s launched under admission %s, limit %s of its ceiling %s\n", launch.Arm.Name, launch.Admission, budget, launch.Arm.Cap)
	return run(ctx)
}

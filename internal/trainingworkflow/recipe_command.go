package trainingworkflow

import (
	"context"
	"fmt"
	"path/filepath"
	"slices"
	"strings"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
)

// recipeCommandAlias opens the alias that binds a training recipe, by its identity, to the command whose run verified
// it. The store is the one home of a recipe's run: a command written beside the checkpoint, in the model's folder,
// changed what every other cell reading that folder consumed (SQA-757).
const recipeCommandAlias = "training/command/"

// recipeCommandContract is the stored form of a recorded command.
var recipeCommandContract = artifact.DocumentContract{Kind: artifact.KindProfile, MediaType: artifact.JSONMediaType, Schema: "overgo/training-command/v1"}

// Record binds command in repository to recipeID, the recipe its run verified, from which the recipe's training proof
// re-runs it (RecipeCommand). A path under the repository's data root is kept as its managed location, as every
// location the store keeps is (SQA-622), so the record holds wherever the store is opened. A later run that verifies the
// recipe records its own command in place of this one; the same command again is no change.
func (command RecordedCommand) Record(ctx context.Context, repository artifact.Repository, recipeID artifact.ID) error {
	if recipeID.Kind() != artifact.KindRecipe {
		return fmt.Errorf("training workflow: a command is recorded in the recipe its run verified, not in %s", recipeID)
	}
	stored := RecordedCommand{Route: command.Route, Args: append([]string{}, command.Args...)}
	if provider, located := repository.(artifact.DataRootProvider); located {
		for index, arg := range stored.Args {
			managed, err := managedArgument(provider.DataRoots(), arg)
			if err != nil {
				return err
			}
			stored.Args[index] = managed
		}
	}
	content, err := artifact.JSONContent(recipeCommandContract, stored)
	if err != nil {
		return err
	}
	move, moved, err := artifact.MoveAlias(ctx, repository, recipeCommandAlias+recipeID.String(), content.Descriptor.ID)
	if err != nil || !moved {
		return err
	}
	_, err = artifact.Publish(ctx, repository, artifact.Batch{
		Key:      recipeCommandAlias + recipeID.String() + "/" + content.Descriptor.ID.String(),
		Contents: []artifact.Content{content}, Aliases: []artifact.AliasBinding{move},
	})
	return err
}

// RecipeCommand reads the command whose run verified recipeID, each managed location in it as its path under the
// reader's data root; found false where no run recorded one in the store.
func RecipeCommand(ctx context.Context, reader artifact.Reader, recipeID artifact.ID) (RecordedCommand, bool, error) {
	id, found, err := artifact.ResolveAlias(ctx, reader, recipeCommandAlias+recipeID.String())
	if err != nil || !found {
		return RecordedCommand{}, false, err
	}
	command, err := artifact.RequireJSON[RecordedCommand](ctx, reader, recipeCommandContract, id)
	if err != nil {
		return RecordedCommand{}, false, err
	}
	provider, located := reader.(artifact.DataRootProvider)
	for index, arg := range command.Args {
		name, value := flagValue(arg)
		managed, isManaged := artifact.ParseManagedLocation(value)
		if !isManaged {
			continue
		}
		if !located {
			return RecordedCommand{}, false, fmt.Errorf("training workflow: recipe %s's command names %s, and its store has no data root to find it under", recipeID, value)
		}
		path, err := managed.Path(provider.DataRoots())
		if err != nil {
			return RecordedCommand{}, false, fmt.Errorf("training workflow: recipe %s's command: %w", recipeID, err)
		}
		command.Args[index] = name + path
	}
	return command, true, nil
}

// managedArgument is arg with a path under roots' managed folders spelled as its managed location, whether arg is the
// path or a flag given it after '='.
func managedArgument(roots dataroot.Roots, arg string) (string, error) {
	name, value := flagValue(arg)
	if !filepath.IsAbs(value) {
		return arg, nil
	}
	managed, inRoot, err := artifact.EncodeManagedLocation(roots, value)
	if err != nil || !inRoot {
		return arg, err
	}
	return name + managed.String(), nil
}

// flagValue splits a flag given its value after '=' into the flag with its '=' and the value; any other argument is
// all value.
func flagValue(arg string) (name, value string) {
	if flagged, joined, given := strings.Cut(arg, "="); given && strings.HasPrefix(flagged, "-") {
		return flagged + "=", joined
	}
	return "", arg
}

// ProofArgs are go's arguments that re-run command as a proof of the recipe its run verified: cmd/train under its route,
// its arguments without the bounds a proof sets itself (withoutProofBounds), then the proof's: -proof, steps updates
// and its checkpoint at out.
func (command RecordedCommand) ProofArgs(steps, out string) []string {
	args := []string{"run", "./cmd/train"}
	if command.Route != "" {
		args = append(args, "-route", command.Route)
	}
	args = append(args, withoutProofBounds(command.Args)...)
	return append(args, "-proof", "-steps", steps, "-out", out)
}

// Flag is the value command gives the flag name, as -name value or -name=value, and whether it gives one.
func (command RecordedCommand) Flag(name string) (string, bool) {
	for index, arg := range command.Args {
		flagged, isFlag := strings.CutPrefix(arg, "-")
		given, value, joined := strings.Cut(strings.TrimPrefix(flagged, "-"), "=")
		switch {
		case !isFlag || given != name:
		case joined:
			return value, true
		case index+1 < len(command.Args):
			return command.Args[index+1], true
		}
	}
	return "", false
}

// withoutProofBounds is args without the flags a proof run of a recorded command sets itself: its output folder and
// step count, given as -name value or -name=value, and -proof, a bool, given as -proof or -proof=value. A bool takes
// no argument after it: read as one that takes a value, -proof had swallowed the argument after it (SQA-715).
func withoutProofBounds(args []string) []string {
	valued := []string{"out", "steps"}
	var kept []string
	for index := 0; index < len(args); index++ {
		flagged, isFlag := strings.CutPrefix(args[index], "-")
		name, _, joined := strings.Cut(strings.TrimPrefix(flagged, "-"), "=")
		switch {
		case !isFlag || !slices.Contains(valued, name) && name != "proof":
			kept = append(kept, args[index])
		case slices.Contains(valued, name) && !joined && index+1 < len(args):
			index++
		}
	}
	return kept
}

// RunCommand is how a run of cmd/train names itself to the recipe it verifies (WithCommand): the command it was given,
// whether a proof can re-run that command, bounded to the proof's steps and output, and whether the run is a proof.
type RunCommand struct {
	Command         RecordedCommand
	Provable, Proof bool
}

// commandKey keys, in a run's context, the command the run is (WithCommand). The key is the package's own.
type commandKey struct{}

// WithCommand gives the run under ctx the command it is, which Observer.Verify reads once the run has parsed its flags
// and records in the recipe the run verified (recordCommand).
func WithCommand(ctx context.Context, command func() RunCommand) context.Context {
	return context.WithValue(ctx, commandKey{}, command)
}

// recordCommand records in recipeID the command the run under ctx is, where WithCommand named one a proof can re-run.
// A proof keeps the command it ran from, as the training run wrote it, and records its own, without the bounds it set
// itself, only where the recipe keeps none: a recipe trained before runs recorded their commands in the store keeps
// none, and its proof runs from the command the run wrote beside its checkpoint.
func recordCommand(ctx context.Context, repository artifact.Repository, recipeID artifact.ID) error {
	named, given := ctx.Value(commandKey{}).(func() RunCommand)
	if !given {
		return nil
	}
	run := named()
	if !run.Provable {
		return nil
	}
	if run.Proof {
		_, kept, err := artifact.ResolveAlias(ctx, repository, recipeCommandAlias+recipeID.String())
		if err != nil || kept {
			return err
		}
		run.Command.Args = withoutProofBounds(run.Command.Args)
	}
	return run.Command.Record(ctx, repository, recipeID)
}

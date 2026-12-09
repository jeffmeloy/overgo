package modelrecipe

import (
	"context"
	"strings"

	"overgo/internal/artifact"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
)

// A trained model holds two marks, each an alias naming its inference recipe. trained says a training run produced the
// model, and measured that its one measurement finished, after which a run of every model leaves it out. Neither is an
// activation: what a model may serve reads as every model's does (ReadModelState).
const (
	trainedAliasPrefix  = "recipe.trained."
	measuredAliasPrefix = "recipe.measured."
)

// MarkTrained records that a training run produced definition's model.
func MarkTrained(ctx context.Context, store artifact.Repository, definition recipe.Definition) error {
	return mark(ctx, store, trainedAliasPrefix, definition.Model, definition.Task, definition.ID)
}

// measuredOn is the prefix of the measured marks taken on machine: a trained model is measured once on each machine,
// and a measurement the store a dual boot shares holds from Windows is none of Linux's (SQA-696: a Linux cycle skipped
// for good two trained models measured on Windows alone). Its host, system and architecture name it, a dot in the host
// read as a dash, so the task and the model follow the first dot after it as in every mark.
func measuredOn(machine runrecord.Machine) string {
	return measuredAliasPrefix + "on-" + strings.ReplaceAll(machine.Host, ".", "-") + "-" + machine.OS + "-" + machine.Arch + "."
}

// MarkMeasured records that a trained model's one measurement on this machine finished under recipeID.
func MarkMeasured(ctx context.Context, store artifact.Repository, model artifact.ID, task recipe.Task, recipeID artifact.ID) error {
	machine, err := runrecord.ThisMachine()
	if err != nil {
		return err
	}
	return mark(ctx, store, measuredOn(machine), model, task, recipeID)
}

// IsTrained says a training run produced model for task.
func IsTrained(ctx context.Context, store artifact.Reader, model artifact.ID, task recipe.Task) (bool, error) {
	_, marked, err := artifact.ResolveAlias(ctx, store, trainedAliasPrefix+string(task)+"."+model.String())
	return marked, err
}

// mark binds one mark of model to recipeID. A mark already bound to it is no change, which a retried run reaches.
func mark(ctx context.Context, store artifact.Repository, prefix string, model artifact.ID, task recipe.Task, recipeID artifact.ID) error {
	name := prefix + string(task) + "." + model.String()
	current, marked, err := artifact.ResolveAlias(ctx, store, name)
	if err != nil || marked && current == recipeID {
		return err
	}
	var previous *artifact.ID
	if marked {
		previous = &current
	}
	_, err = artifact.Publish(ctx, store, artifact.Batch{
		Key: "recipe/mark/" + name + "/" + recipeID.String(), Aliases: []artifact.AliasBinding{artifact.AliasMoveFrom(name, recipeID, previous)},
	})
	return err
}

// ParseTrainedAlias names the model a trained mark is of.
func ParseTrainedAlias(name string) (artifact.ID, bool) {
	model, _, marked := parseModelAlias(trainedAliasPrefix, name)
	return model, marked
}

// MeasuredHere reads the measured marks taken on this machine: the model a mark is of, and none for a mark another
// machine took or one taken before marks named their machine.
func MeasuredHere() (func(name string) (artifact.ID, bool), error) {
	machine, err := runrecord.ThisMachine()
	if err != nil {
		return nil, err
	}
	prefix := measuredOn(machine)
	return func(name string) (artifact.ID, bool) {
		model, _, marked := parseModelAlias(prefix, name)
		return model, marked
	}, nil
}

// MeasuredAnywhere names the model a measured mark is of, whichever machine took it. A training proof shows that a
// model's training reproduces, which no machine changes, so one taken on any machine stands for every machine; the
// model's other cells are measured on each (MeasuredHere). vision-bridge-9b's proofs, run on Windows through the
// caption-projector route, were refused on Linux once the mark named its machine (2026-12-09).
func MeasuredAnywhere(name string) (artifact.ID, bool) {
	rest, marked := strings.CutPrefix(name, measuredAliasPrefix)
	if machine, on := strings.CutPrefix(rest, "on-"); on {
		_, rest, marked = strings.Cut(machine, ".")
	}
	if !marked {
		return artifact.ID{}, false
	}
	model, _, parsed := parseModelAlias("", rest)
	return model, parsed
}

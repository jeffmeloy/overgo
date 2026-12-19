package main

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"os"
	"strings"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/evaluation"
	"overgo/internal/jsonfile"
	"overgo/internal/modelrecipe"
	"overgo/internal/overgodb"
	"overgo/internal/recipe"
)

// selectServing derives which recipe serves a task from published
// evaluation and resource evidence in the store: candidates admit through
// the verified evidence gate, the baseline's measured value is the
// threshold, and the recorded decision prints with its committed identity.
func selectServing(arguments []string) error {
	flags := flag.NewFlagSet("recipe select", flag.ContinueOnError)
	taskFlag := flags.String("task", string(recipe.TaskInference), "recipe task the selection serves")
	metricFlag := flags.String("metric", "", "published evaluation metric the selection is judged on")
	baselineFlag := flags.String("baseline", "", "baseline evaluation evidence artifact ID; its measured value is the threshold")
	candidatesFlag := flags.String("candidates", "", "comma-separated candidate evaluation evidence artifact IDs")
	screen := flags.String("screen", "", "freeze fixed, category and request choices for a workload JSON file without publishing a decision")
	if err := flags.Parse(arguments); err != nil {
		return err
	}
	if strings.TrimSpace(*metricFlag) == "" || strings.TrimSpace(*baselineFlag) == "" ||
		strings.TrimSpace(*candidatesFlag) == "" || flags.NArg() != 0 {
		return errors.New(
			"usage: recipe select -metric <name> -baseline <evidence-id> -candidates <evidence-id,...> [-task <task>] [-screen <workload.json>]",
		)
	}
	baseline, err := artifact.ParseID(*baselineFlag)
	if err != nil {
		return err
	}
	var candidates []artifact.ID
	for text := range strings.SplitSeq(*candidatesFlag, ",") {
		id, err := artifact.ParseID(strings.TrimSpace(text))
		if err != nil {
			return err
		}
		candidates = append(candidates, id)
	}
	roots, err := dataroot.Resolve()
	if err != nil {
		return err
	}
	ctx := context.Background()
	encoder := json.NewEncoder(os.Stdout)
	encoder.SetEscapeHTML(false)
	if *screen != "" {
		var input modelrecipe.RoutingWorkload
		if err := jsonfile.DecodeStrict(dataroot.ReadPath(*screen), &input); err != nil {
			return err
		}
		store, err := overgodb.OpenReadOnly(roots.Store)
		if err != nil {
			return err
		}
		defer store.Close()
		result, err := evaluation.ScreenServingRoutes(ctx, store, recipe.Task(*taskFlag), *metricFlag, baseline, candidates, input)
		if err != nil {
			return err
		}
		return encoder.Encode(result)
	}
	store, err := overgodb.Open(roots.Store)
	if err != nil {
		return err
	}
	defer store.Close()
	decision, err := evaluation.SelectServingRecipe(
		ctx, store, recipe.Task(*taskFlag), *metricFlag, baseline, candidates,
	)
	if err != nil {
		return err
	}
	if err := encoder.Encode(decision); err != nil {
		return err
	}
	_, err = os.Stdout.WriteString(decision.ID.String() + "\n")
	return err
}

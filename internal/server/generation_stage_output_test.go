package server

import (
	"context"
	"encoding/json"
	"slices"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/capabilityruntime"
	"overgo/internal/mediacapability"
	"overgo/internal/modelrecipe"
	"overgo/internal/overgodbtest"
	"overgo/internal/recipe"
	"overgo/internal/seriesforecast"
	"overgo/internal/tabularicl"
	"overgo/internal/testcheck"
)

// TestARunPublishesTheOutputItsStageStored holds a forecasting model and a table model to running from the page's
// workspace over a real store (page-close/real-use). Each is listed among the workspace's capabilities, which neither
// was while the listing asked the store for pictures, clips, speech and questions about pictures alone. And each run
// ends with its output cited by its run record. A model's stage stores its output as it runs, under the model's own
// contract, so the record that publishes the output beside it must name that same artifact: published as a plain text
// answer, the same bytes were one identity under two descriptions, which the store refuses, and every such run from
// the page failed as it ended. The executor here is a stand-in that does what the stage does: it stores the output
// under the model package's contract and returns it. A forecasting model's listing also carries the levels its
// capability reads from the model's directory, by which a page reads the flat list a forecast is.
func TestARunPublishesTheOutputItsStageStored(t *testing.T) {
	t.Parallel()
	forecast := seriesforecast.Forecast{4.5, 5, 5.5}
	prediction := tabularicl.Prediction{Values: []float32{.25, .75}, Rows: 1, OutDim: 2}
	for _, test := range []struct {
		task    recipe.Task
		request string
		output  any
		stored  func() (artifact.Content, error)
		levels  []float64
	}{
		{recipe.TaskForecast, `[1,2,3,4]`, forecast, forecast.Content, []float64{0.1, 0.9}},
		{recipe.TaskTabular, `{"task":"classification","x":[1],"y":[0],"rows":1,"cols":1,"train_rows":1}`, prediction, prediction.Content, nil},
	} {
		t.Run(string(test.task), func(t *testing.T) {
			t.Parallel()
			ctx := t.Context()
			store := overgodbtest.Open(t, t.TempDir())
			activateModel(t, store, func(model artifact.ID) (recipe.Definition, error) {
				return modelrecipe.CapabilityDefinition(test.task, model)
			})
			stored := testcheck.Must(test.stored())(t)
			var levels func(string) ([]float64, error)
			if test.levels != nil {
				levels = func(string) ([]float64, error) { return test.levels, nil }
			}
			catalog := map[recipe.Task]mediacapability.Capability{test.task: {
				Levels: levels,
				Execute: func(ctx context.Context, repository artifact.Repository, _ string, _ modelrecipe.CapabilityEvidenceSelection, _ string) (any, error) {
					if _, err := artifact.Publish(ctx, repository, artifact.Batch{Key: "fixture/stage-output/" + string(test.task), Contents: []artifact.Content{stored}}); err != nil {
						return nil, err
					}
					return capabilityruntime.Measured{Output: test.output}, nil
				},
			}}
			workspace := NewStoreGenerationWorkspace(store, BindGenerationCatalog(catalog, mediacapability.Controls, mediacapability.OutputContent), 16)
			capabilities, err := workspace.WorkflowCapabilities(ctx, workflowGeneration)
			if err != nil || len(capabilities) != 1 || capabilities[0].Task != test.task || capabilities[0].Refusal != "" {
				t.Fatalf("the workspace lists %+v, %v; want the one %s model the store activates", capabilities, err, test.task)
			}
			if !slices.Equal(capabilities[0].Levels, test.levels) {
				t.Fatalf("the %s model is listed with the levels %v, want %v", test.task, capabilities[0].Levels, test.levels)
			}
			completion, err := workspace.ExecuteWorkflow(ctx, workflowGeneration, capabilities[0], json.RawMessage(test.request), &recordingReporter{})
			if err != nil {
				t.Fatalf("the run failed as it ended: %v", err)
			}
			if !slices.Equal(completion.Outputs, []artifact.ID{stored.Descriptor.ID}) {
				t.Fatalf("the run cites the outputs %v, want the one its stage stored, %s", completion.Outputs, stored.Descriptor.ID)
			}
		})
	}
}

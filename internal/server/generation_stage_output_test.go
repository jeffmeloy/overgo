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
	"overgo/internal/recipecontract"
	"overgo/internal/seriesforecast"
	"overgo/internal/speechactivity"
	"overgo/internal/tabularicl"
	"overgo/internal/testcheck"
)

// TestARunPublishesTheOutputItsStageStored holds a forecasting model, a table model and a model that hears speech to
// running from the page's workspace over a real store (page-close/real-use, page-voice/hears-stop). Each is listed
// among the workspace's capabilities, the last with the sound its recording must be. The first two were listed to no
// page: neither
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
	heard := []recipecontract.ActivitySegment{{Span: recipecontract.SampleSpan{Start: 4320, End: 16000}, Confidence: 0.5}}
	for _, test := range []struct {
		task    recipe.Task
		request string
		output  any
		stored  func() (artifact.Content, error)
		levels  []float64
	}{
		{recipe.TaskForecast, `[1,2,3,4]`, forecast, forecast.Content, []float64{0.1, 0.9}},
		{recipe.TaskTabular, `{"task":"classification","x":[1],"y":[0],"rows":1,"cols":1,"train_rows":1}`, prediction, prediction.Content, nil},
		{recipe.TaskActivityDetection, `{"recording":"file:sha256:0000000000000000000000000000000000000000000000000000000000000000"}`, heard,
			func() (artifact.Content, error) { return speechactivity.SegmentsContent(heard) }, nil},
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
			// A model that hears speech is listed with one control, a stored recording of the sound its frontend reads.
			if test.task == recipe.TaskActivityDetection {
				controls := capabilities[0].Controls
				if len(controls) != 1 || controls[0].Name != "recording" || controls[0].Media != "audio" || controls[0].Audio == nil || controls[0].Audio.Format.SampleRate != 16000 || controls[0].Audio.Format.Channels != 1 {
					t.Fatalf("the model that hears speech is listed with the controls %+v, want one stored recording at 16 kHz in one channel", controls)
				}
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

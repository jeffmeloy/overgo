package main

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"slices"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/evaluation"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
	"overgo/internal/testcheck"
)

type forecastFixture struct {
	horizons []int
}

func (f *forecastFixture) Forecast(series []float32, steps int) ([]float32, error) {
	f.horizons = append(f.horizons, steps)
	values := make([]float32, steps)
	for i := range values {
		values[i] = series[len(series)-1]
	}
	return values, nil
}

func TestEvaluationRuntimeReports(t *testing.T) {
	opened := openPublishedCapability(t, manifest{CodeCommit: hostedTestCommit}, recipe.TaskForecast, capabilityOf(recipe.TaskForecast), nil, false)
	testcheck.NoError(t, opened.err)
	session := opened.session.(*capabilitySession)
	defer session.Close()
	store := session.store
	runtime := &forecastFixture{}
	campaign := session.campaign.On(runtime)
	// The two windows of TestSeriesForecastScoresTheMeanAbsoluteErrorOfEveryStep
	// have different lengths. A mean over windows would give the wrong score.
	data := testcheck.Must(json.Marshal(evaluation.SeriesForecastSuite{
		Kind: "series-forecast", Schema: "fixture/v1", Source: "fixture", Cases: []evaluation.SeriesForecastCase{
			{Name: "rising", Context: []float32{1, 2, 3}, Target: []float32{4, 5}},
			{Name: "flat", Context: []float32{7, 7}, Target: []float32{7, 9, 7}},
		},
	}))(t)
	suite := testcheck.Must(campaign.CompileSuite(t.Context(), data))(t)
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	stopped, err := campaign.Evaluate(evaluation.WithProgress(ctx, func(evaluation.Progress) { cancel() }), suite)
	if !errors.Is(err, context.Canceled) || !slices.Equal(runtime.horizons, []int{2}) || stopped.Report.Valid() {
		t.Errorf("cancelled after one window: requests %v, report %v, error %v", runtime.horizons, stopped.Report, err)
	}
	run := testcheck.Must(runrecord.RequireRun(t.Context(), store, stopped.Run))(t)
	if run.Outcome != runrecord.OutcomeCancelled || len(run.Outputs) != 0 {
		t.Fatalf("cancelled run = %+v", run)
	}
	runtime.horizons = nil
	result := testcheck.Must(campaign.Evaluate(t.Context(), suite))(t)
	if !slices.Equal(runtime.horizons, []int{2, 3}) || len(result.Metrics) != 1 || result.Metrics[0].Name != "mean_absolute_error" ||
		result.Metrics[0].Direction != runrecord.DirectionMinimize || result.Metrics[0].Value != 1 {
		t.Fatalf("requests %v, metrics %+v", runtime.horizons, result.Metrics)
	}
	content := testcheck.Must(artifact.RequireTypedContent(t.Context(), store, result.Report))(t)
	descriptor := suite.Descriptor()
	// Report identities depend on the serialized field order as well as the scores.
	want := fmt.Sprintf(`{"version":1,"plan":"%s","dataset":"%s","observations":[{"name":"rising","mean_absolute_error":1.5},{"name":"flat","mean_absolute_error":0.6666666666666666}],"steps":5,"mean_absolute_error":1}`, descriptor.Plan, descriptor.Dataset)
	if string(content.Data) != want {
		t.Fatalf("forecast report = %s, want %s", content.Data, want)
	}
}

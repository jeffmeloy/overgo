package seriesforecast

import (
	"errors"
	"math"

	"overgo/internal/artifact"
	"overgo/internal/modelrecipe"
	"overgo/internal/workflowruntime"
)

var forecastContract = artifact.DocumentContract{Kind: artifact.KindOutput, MediaType: artifact.JSONMediaType, Schema: "overgo.forecast-output.v1"}

// Forecast is the stage's output, the numbers that follow a series. It is a type of its own so that what publishes a
// run's output tells a forecast from any other list of numbers (an image's embedding is one) and names the artifact
// the stage stored.
type Forecast []float32

// Content is the forecast as the store holds it, under the forecast's own contract. The stage stores it, and a run
// record that cites the stage's output publishes this same artifact: published under another contract, the same bytes
// are one identity with two descriptions, which the store refuses (page-close/real-use).
func (forecast Forecast) Content() (artifact.Content, error) {
	return artifact.JSONContent(forecastContract, forecast)
}

func ValidateRequest(series []float32) error {
	if len(series) == 0 {
		return errors.New("seriesforecast: input series is empty")
	}
	for _, value := range series {
		if math.IsNaN(float64(value)) || math.IsInf(float64(value), 0) {
			return errors.New("seriesforecast: input series contains a non-finite value")
		}
	}
	return nil
}

// RegisterRuntime binds one loaded model to its forecast stage.
func RegisterRuntime(runtime *workflowruntime.Runtime, modelID artifact.ID, model *Model) error {
	if model == nil {
		return errors.New("seriesforecast: incomplete runtime binding")
	}
	return workflowruntime.RegisterScalarStage(
		runtime, modelrecipe.ModuleForecastSeries, modelID,
		func(series []float32) (Forecast, error) {
			if err := ValidateRequest(series); err != nil {
				return nil, err
			}
			return model.Forecast(series)
		},
		Forecast.Content,
	)
}

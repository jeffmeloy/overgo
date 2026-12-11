package tabularicl

import (
	"errors"

	"overgo/internal/artifact"
	"overgo/internal/modelrecipe"
	"overgo/internal/workflowruntime"
)

var predictionContract = artifact.DocumentContract{Kind: artifact.KindOutput, MediaType: artifact.JSONMediaType, Schema: "overgo.tabular-output.v1"}

// Prediction: shaped tabular runtime output.
type Prediction struct {
	Values []float32 `json:"predictions"`
	Rows   int       `json:"rows"`
	OutDim int       `json:"output_dim"`
}

// Content is the prediction as the store holds it, under the table model's own contract. The stage stores it, and a
// run record that cites the stage's output publishes this same artifact (page-close/real-use).
func (prediction Prediction) Content() (artifact.Content, error) {
	return artifact.JSONContent(predictionContract, prediction)
}

// RegisterRuntime binds one loaded model to its tabular stage.
func RegisterRuntime(runtime *workflowruntime.Runtime, modelID artifact.ID, model *Model) error {
	if model == nil {
		return errors.New("tabularicl: incomplete runtime binding")
	}
	return workflowruntime.RegisterScalarStage(
		runtime, modelrecipe.ModuleTabularPredict, modelID,
		func(table Request) (Prediction, error) {
			values, outDim, err := model.Predict(table)
			if err != nil {
				return Prediction{}, err
			}
			if outDim <= 0 || table.Rows <= 0 || len(values) != table.Rows*outDim {
				return Prediction{}, errors.New("tabularicl: predictor returned invalid output geometry")
			}
			return Prediction{Values: values, Rows: table.Rows, OutDim: outDim}, nil
		},
		Prediction.Content,
	)
}

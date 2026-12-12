package server

import (
	"context"

	"overgo/internal/capabilityruntime"
)

// servedModel is the served model as the session director holds it, which only a lease yields (requestSession):
// requests generate on its Generator, the ContinuousGenerator where MaxConcurrent > 1 and model itself otherwise, and
// attention and state analysis, adapter scales, embeddings, ranking, slot state and evaluation runs run on model. A
// park parks the Generator, the object requests run on.
type servedModel struct {
	Generator
	model Generator
	park  capabilityruntime.ResidentPark
}

// newServedModel holds generation, what requests run on, over model; it parks where generation parks.
func newServedModel(generation, model Generator) servedModel {
	park, _ := generation.(capabilityruntime.ResidentPark)
	return servedModel{Generator: generation, model: model, park: park}
}

// Park is the release and restore of what requests run on, nil where it cannot be parked (capabilityruntime.Parkable).
func (served servedModel) Park() capabilityruntime.ResidentPark { return served.park }

// Close closes what requests generate on; the model's own owner closes the model.
func (served servedModel) Close(ctx context.Context) error {
	if closer, ok := served.Generator.(interface{ Close(context.Context) error }); ok {
		return closer.Close(ctx)
	}
	return nil
}

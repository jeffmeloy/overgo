package speechactivity

import (
	"context"

	"overgo/internal/artifact"
	"overgo/internal/recipecontract"
)

// RequireSegments loads canonical activity output for source-bound composition.
func RequireSegments(ctx context.Context, reader artifact.Reader, id artifact.ID) (recipecontract.ActivitySegments, error) {
	return artifact.RequireCanonicalJSON[recipecontract.ActivitySegments](ctx, reader, activityContract, id)
}

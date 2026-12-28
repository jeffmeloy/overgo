package capabilityruntime

import (
	"context"
	"errors"
	"fmt"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/modelrecipetest"
	"overgo/internal/recipe"
	"overgo/internal/testcheck"
	"overgo/internal/workflowruntime"
)

// TestTheDirectorRetiresOnlyARefusingSession serves requests from a director
// whose resident session refuses some of them (ErrResidentRefuses), as a
// session does that needs more beside what it holds than the device has left.
// A request the session takes is served by it and loads nothing. A request it
// refuses is served all the same: the session is closed and one is loaded for
// the request, as it would have been with none resident, and the answer is
// that request's. A reset that fails otherwise, a read or an allocation, had
// retired the session too and loaded another at full cost, the failure unsaid
// (director-retire): it fails the request with its error, the session stays,
// and the next request is served by it, loading nothing. A request cancelled
// as its session resets ends with its cancellation, loading nothing, and the
// session stays the same way. It does not run in parallel: a load closes the
// idle sessions of every director in the process (ReleaseIdleSessions).
func TestTheDirectorRetiresOnlyARefusingSession(t *testing.T) {
	store, _, program := capabilityFixture(t, "refusing-session")
	loads, resets, closes := 0, 0, 0
	refusal := fmt.Errorf("the session cannot hold this request beside what it holds (%w)", ErrResidentRefuses)
	unread := errors.New("the session's state could not be read back")
	var refuse func(context.Context, scalarRequest) error
	director := testcheck.Must(NewModelSessionDirector[scalarRequest, *cachedScalarModel, int](
		"scalar", "host", 1, func(scalarRequest) error { return nil },
		func(_ context.Context, _ artifact.Repository, _ string, _ recipe.Program, request scalarRequest) (*cachedScalarModel, error) {
			loads++
			return &cachedScalarModel{bias: request.Value, closed: &closes}, nil
		},
		func(ctx context.Context, model *cachedScalarModel, request scalarRequest) error {
			resets++
			if err := refuse(ctx, request); err != nil {
				return err
			}
			model.bias = request.Value
			return nil
		},
		func(runtime *workflowruntime.Runtime, bound artifact.ID, model *cachedScalarModel) error {
			return workflowruntime.RegisterJSONStage[scalarRequest, int](
				runtime, scalarModule, bound, artifact.DocumentContract{Kind: artifact.KindOutput, MediaType: artifact.JSONMediaType, Schema: "test.refusing-session-output.v1"},
				func(request scalarRequest) (int, error) { return request.Value + model.bias, nil },
			)
		},
	))(t)
	defer director.Close()
	execute := director.Executor()
	execution := modelrecipetest.CandidateExecution(t, store, program)
	taken := func(context.Context, scalarRequest) error { return nil }
	refused := func(context.Context, scalarRequest) error { return refusal }
	failed := func(context.Context, scalarRequest) error { return unread }
	for _, step := range []struct {
		what                  string
		raw                   string
		reset                 func(context.Context, scalarRequest) error
		want                  int
		fails                 error
		loads, resets, closes int
	}{
		{"the first request", `{"value":4}`, taken, 8, nil, 1, 0, 0},
		{"a request the session takes", `{"value":5}`, taken, 10, nil, 1, 1, 0},
		{"a request the session refuses", `{"value":6}`, refused, 12, nil, 2, 2, 1},
		{"a request the session loaded for that one takes", `{"value":7}`, taken, 14, nil, 2, 3, 1},
		{"a request whose reset fails otherwise", `{"value":8}`, failed, 0, unread, 2, 4, 1},
		{"a request the session kept takes", `{"value":9}`, taken, 18, nil, 2, 5, 1},
		{"another it refuses", `{"value":10}`, refused, 20, nil, 3, 6, 2},
	} {
		refuse = step.reset
		got, err := execute(t.Context(), store, "model", execution, step.raw)
		if !errors.Is(err, step.fails) || step.fails == nil && (err != nil || Unwrap(got) != step.want) || loads != step.loads || resets != step.resets || closes != step.closes {
			t.Fatalf("%s: %v, %v, after %d loads, %d resets and %d closes; want %d or %v after %d, %d and %d",
				step.what, Unwrap(got), err, loads, resets, closes, step.want, step.fails, step.loads, step.resets, step.closes)
		}
	}
	// A cancelled request: the reset's failure is the cancellation's, no other session is loaded for it, and the
	// session stays.
	cancelled, cancel := context.WithCancel(t.Context())
	refuse = func(ctx context.Context, _ scalarRequest) error {
		cancel()
		return ctx.Err()
	}
	if _, err := execute(cancelled, store, "model", execution, `{"value":11}`); !errors.Is(err, context.Canceled) || loads != 3 || closes != 2 {
		t.Fatalf("a cancelled request ended with %v after %d loads and %d closes; want its cancellation, no load for it, and the session that held it kept", err, loads, closes)
	}
	// The request after it is served by the session that stayed.
	refuse = taken
	if got, err := execute(t.Context(), store, "model", execution, `{"value":12}`); err != nil || Unwrap(got) != 24 || loads != 3 {
		t.Fatalf("after a cancelled request the next gave %v, %v after %d loads; want it served by the session that stayed", Unwrap(got), err, loads)
	}
}

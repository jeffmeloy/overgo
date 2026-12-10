package processcontrol

import (
	"context"
	"errors"
	"syscall"
	"testing"

	"overgo/internal/testcheck"
)

// TestATerminationEndsTheContextWithItsName holds SignalContext to SIGTERM as to an interrupt (SQA-723): the context
// ends, its cause naming the signal, so a command ends its work and runs what it defers, where SIGTERM had ended the
// process with nothing it deferred run.
func TestATerminationEndsTheContextWithItsName(t *testing.T) {
	ctx, stop := SignalContext(t.Context())
	defer stop()
	testcheck.NoError(t, syscall.Kill(syscall.Getpid(), syscall.SIGTERM))
	<-ctx.Done()
	var signalled SignalError
	if !errors.As(context.Cause(ctx), &signalled) || signalled.Signal != syscall.SIGTERM {
		t.Fatalf("the context ended by %v; want SIGTERM named", context.Cause(ctx))
	}
}

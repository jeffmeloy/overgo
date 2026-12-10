package main

import (
	"context"
	"io"
	"os"
	"testing"

	"overgo/internal/endtest"
)

// TestWorkerEndChild is the worker TestAWorkerIsAskedToEndWithItsRun starts (endtest.RunChild).
func TestWorkerEndChild(t *testing.T) { endtest.RunChild() }

// TestAWorkerIsAskedToEndWithItsRun holds an evaluation's workers to its run's context (SQA-728): when it ends, as a
// SIGTERM to the evaluation ends it, the worker is asked to end and gets to say so, where it had been killed with the
// parent before it kept what it measured.
func TestAWorkerIsAskedToEndWithItsRun(t *testing.T) {
	endtest.AskedToEnd(t, func(ctx context.Context, stdout io.Writer, environment []string) error {
		return processReadings(os.Args[0])(ctx, []string{"-test.run=^TestWorkerEndChild$"}, environment, stdout, io.Discard)
	})
}

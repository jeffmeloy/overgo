package main

import (
	"context"
	"io"
	"os"
	"testing"

	"overgo/internal/endtest"
)

// TestToolEndChild is the tool TestAToolIsAskedToEndWithItsRun starts (endtest.RunChild).
func TestToolEndChild(t *testing.T) { endtest.RunChild() }

// TestAToolIsAskedToEndWithItsRun holds a landing's and a measurement's tools to their run's context (SQA-728): when
// it ends, as a SIGTERM to the loop ends it, the tool is asked to end and gets to say so, where it had been killed with
// the loop, the gate's and validate's state left behind them.
func TestAToolIsAskedToEndWithItsRun(t *testing.T) {
	endtest.AskedToEnd(t, func(ctx context.Context, stdout io.Writer, environment []string) error {
		return runToolEnvContext(ctx, environment, nil, stdout, io.Discard, os.Args[0], "-test.run=^TestToolEndChild$")
	})
}

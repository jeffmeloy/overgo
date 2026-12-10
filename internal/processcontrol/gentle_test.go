// Package processcontrol_test holds the tests of processcontrol that start a child through endtest, which imports
// processcontrol, so they run outside the package.
package processcontrol_test

import (
	"context"
	"io"
	"os"
	"testing"

	"overgo/internal/endtest"
	"overgo/internal/processcontrol"
)

// TestGentleChild is the child TestARunASignalEndedAsksItsChildrenToEnd starts (endtest.RunChild).
func TestGentleChild(t *testing.T) { endtest.RunChild() }

// TestARunASignalEndedAsksItsChildrenToEnd holds a run whose context a signal ended (processcontrol.SignalContext) to
// asking its tree to end (SQA-723, SQA-731): the child gets SIGTERM, ends in its own time and says what it would say,
// and the receipt says it was interrupted, whoever started it. A flag each caller had to set left validate's cells, the
// training command and train's measurement killed, their flushes dropped and their scratch left behind. A run whose
// context ended for any other reason still kills its tree.
func TestARunASignalEndedAsksItsChildrenToEnd(t *testing.T) {
	child := func(ctx context.Context, stdout io.Writer, environment []string) processcontrol.Receipt {
		receipt, _ := processcontrol.Run(ctx, processcontrol.Command{Path: os.Args[0], Args: []string{"-test.run=^TestGentleChild$"}, Env: environment, Stdout: stdout})
		return receipt
	}
	receipt := endtest.AskedToEnd(t, child)
	if !receipt.Interrupted || receipt.TreeTerminated {
		t.Fatalf("a run a signal ended was interrupted %t and killed %t; want its child asked to end", receipt.Interrupted, receipt.TreeTerminated)
	}
	killed := endtest.Killed(t, child)
	if killed.Interrupted || !killed.TreeTerminated {
		t.Fatalf("a run cancelled without a signal was interrupted %t and killed %t; want its tree killed", killed.Interrupted, killed.TreeTerminated)
	}
}

package processcontrol

import (
	"context"
	"io"
	"os"
	"testing"

	"overgo/internal/endtest"
)

// TestGentleChild is the child TestAGentleRunIsAskedToEnd starts (endtest.RunChild).
func TestGentleChild(t *testing.T) { endtest.RunChild() }

// TestAGentleRunIsAskedToEnd holds a Gentle command to being asked to end where its context ends (SQA-723): its tree
// gets SIGTERM, ends in its own time and says what it would say, and the receipt says it was interrupted, where a run
// whose context ended had its tree killed, so validate never flushed what its run had buffered.
func TestAGentleRunIsAskedToEnd(t *testing.T) {
	receipt := endtest.AskedToEnd(t, func(ctx context.Context, stdout io.Writer, environment []string) Receipt {
		receipt, _ := Run(ctx, Command{Path: os.Args[0], Args: []string{"-test.run=^TestGentleChild$"}, Env: environment, Stdout: stdout, Gentle: true})
		return receipt
	})
	if !receipt.Interrupted || receipt.TreeTerminated {
		t.Fatalf("a gentle run whose context ended was interrupted %t and killed %t; want it asked to end", receipt.Interrupted, receipt.TreeTerminated)
	}
}

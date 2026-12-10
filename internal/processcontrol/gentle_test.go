package processcontrol

import (
	"bufio"
	"context"
	"io"
	"os"
	"os/signal"
	"syscall"
	"testing"
)

// gentleChild names, to a process of this test binary, that it is the child TestAGentleRunIsAskedToEnd asks to end.
const gentleChild = "OVERGO_TEST_GENTLE_CHILD"

// TestGentleChild is the child TestAGentleRunIsAskedToEnd starts: it says it is ready, and on SIGTERM says so and
// ends. It passes at once in any other run.
func TestGentleChild(t *testing.T) {
	if os.Getenv(gentleChild) == "" {
		return
	}
	asked := make(chan os.Signal, 1)
	signal.Notify(asked, syscall.SIGTERM)
	os.Stdout.WriteString("ready\n")
	<-asked
	os.Stdout.WriteString("asked to end\n")
}

// TestAGentleRunIsAskedToEnd holds a Gentle command to being asked to end where its context ends (SQA-723): its tree
// gets SIGTERM, ends in its own time and says what it would say, and the receipt says it was interrupted, where a run
// whose context ended had its tree killed, so validate never flushed what its run had buffered.
func TestAGentleRunIsAskedToEnd(t *testing.T) {
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	read, write := io.Pipe()
	said := make(chan []string, 1)
	go func() {
		var lines []string
		for scanned := bufio.NewScanner(read); scanned.Scan(); {
			lines = append(lines, scanned.Text())
			if scanned.Text() == "ready" {
				cancel()
			}
		}
		said <- lines
	}()
	receipt, err := Run(ctx, Command{Path: os.Args[0], Args: []string{"-test.run=^TestGentleChild$"}, Env: append(os.Environ(), gentleChild+"=1"),
		Stdout: write, Gentle: true})
	_ = write.Close()
	lines := <-said
	if !receipt.Interrupted || receipt.TreeTerminated || len(lines) < 2 || lines[1] != "asked to end" {
		t.Fatalf("a gentle run whose context ended was interrupted %t, killed %t, and said %q (%v); want it asked to end and saying so",
			receipt.Interrupted, receipt.TreeTerminated, lines, err)
	}
}

// Package endtest holds a test's check that a run asks the process it supervises to end when the run's context ends,
// and the child that says so: the SIGTERM a run sends where it would kill (processcontrol.Command.Gentle, SQA-723,
// SQA-728).
package endtest

import (
	"bufio"
	"context"
	"io"
	"os"
	"os/signal"
	"syscall"
	"testing"
)

// Child names, to a process of a test binary, that it is the child a check starts.
const Child = "OVERGO_TEST_END_CHILD"

// childSaid is what the child says once it is asked to end.
const childSaid = "asked to end"

// RunChild is the body of the test a check starts as its child: where Child is set, it says it is ready, and on SIGTERM
// says so and ends; it does nothing in any other run.
func RunChild() {
	if os.Getenv(Child) == "" {
		return
	}
	asked := make(chan os.Signal, 1)
	signal.Notify(asked, syscall.SIGTERM)
	os.Stdout.WriteString("ready\n")
	<-asked
	os.Stdout.WriteString(childSaid + "\n")
}

// AskedToEnd runs start, which starts the child (RunChild) with environment and its standard output to stdout, under a
// context it ends once the child says it is ready, and fails t unless the child says it was asked to end, where it had
// been killed. It returns what start returned.
func AskedToEnd[T any](t testing.TB, start func(ctx context.Context, stdout io.Writer, environment []string) T) T {
	t.Helper()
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
	ended := start(ctx, write, append(os.Environ(), Child+"=1"))
	_ = write.Close()
	if lines := <-said; len(lines) < 2 || lines[1] != childSaid {
		t.Fatalf("a child whose run ended said %q; want it asked to end and saying so", lines)
	}
	return ended
}

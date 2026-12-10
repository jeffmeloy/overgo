// Package endtest holds a test's check that a run a signal ends asks the process it supervises to end, and the child
// that says so: the SIGTERM a run sends where it would kill (processcontrol.SignalContext, SQA-723, SQA-728, SQA-731).
package endtest

import (
	"bufio"
	"context"
	"io"
	"os"
	"os/signal"
	"overgo/internal/processcontrol"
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
// context a signal ends (processcontrol.SignalError, as SignalContext ends it) once the child says it is ready, and fails
// t unless the child says it was asked to end, where it had been killed. It returns what start returned.
func AskedToEnd[T any](t testing.TB, start func(ctx context.Context, stdout io.Writer, environment []string) T) T {
	t.Helper()
	lines, ended := endWhenReady(t, processcontrol.SignalError{Signal: syscall.SIGTERM}, start)
	if len(lines) < 2 || lines[1] != childSaid {
		t.Fatalf("a child whose run a signal ended said %q; want it asked to end and saying so", lines)
	}
	return ended
}

// Killed is AskedToEnd for a context that ends for another reason than a signal: it fails t if the child says it was
// asked to end, where it is killed.
func Killed[T any](t testing.TB, start func(ctx context.Context, stdout io.Writer, environment []string) T) T {
	t.Helper()
	lines, ended := endWhenReady(t, context.Canceled, start)
	if len(lines) != 1 || lines[0] != "ready" {
		t.Fatalf("a child whose run ended without a signal said %q; want it killed once ready", lines)
	}
	return ended
}

// endWhenReady runs start under a context it ends with cause once the child says it is ready, and returns what the
// child said and what start returned.
func endWhenReady[T any](t testing.TB, cause error, start func(ctx context.Context, stdout io.Writer, environment []string) T) ([]string, T) {
	t.Helper()
	ctx, cancel := context.WithCancelCause(t.Context())
	defer cancel(nil)
	read, write := io.Pipe()
	said := make(chan []string, 1)
	go func() {
		var lines []string
		for scanned := bufio.NewScanner(read); scanned.Scan(); {
			lines = append(lines, scanned.Text())
			if scanned.Text() == "ready" {
				cancel(cause)
			}
		}
		said <- lines
	}()
	ended := start(ctx, write, append(os.Environ(), Child+"=1"))
	_ = write.Close()
	return <-said, ended
}

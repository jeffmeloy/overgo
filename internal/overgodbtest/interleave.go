package overgodbtest

import (
	"context"
	"testing"
)

// CommitDuringWalk returns a context for one walk over a store and a report
// of whether write ran: write runs once, as the walk's second store read
// checks the context, so its commits land between the walk's first read and
// every read after it, at one point a test can name and with no goroutine or
// wait. Every store read checks its context (context.Cause) before it takes
// the store's lock, and a context with no cancellation answers Cause with
// its Err, so the check is where the write runs. write commits through its
// own context, the test's.
func CommitDuringWalk(t testing.TB, write func(context.Context)) (context.Context, func() bool) {
	t.Helper()
	walk := &walkContext{Context: context.WithoutCancel(t.Context()), write: func() { write(t.Context()) }}
	return walk, func() bool { return walk.checks >= 2 }
}

type walkContext struct {
	context.Context
	write  func()
	checks int
}

// Err counts a store read's look at the walk's context and commits the write at the second; the walk is never
// cancelled.
func (walk *walkContext) Err() error {
	walk.checks++
	if walk.checks == 2 {
		walk.write()
	}
	return nil
}

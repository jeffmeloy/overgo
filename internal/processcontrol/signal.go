package processcontrol

import (
	"context"
	"os"
	"os/signal"
	"syscall"
)

// SignalError is the cause of a SignalContext the signal it names ended.
type SignalError struct{ Signal os.Signal }

// Error names the signal that ended the context.
func (e SignalError) Error() string { return "ended by a signal: " + e.Signal.String() }

// SignalContext is parent until an interrupt or a termination signal arrives, which ends it with the signal as its
// cause (SignalError), so a command ends its work as it would when asked by either and runs what it defers (a run's
// records flushed, its scratch removed); a second signal ends the process at once, and stop lets the signals end it
// again. A command that heard only the interrupt was ended by systemd's and kill's SIGTERM with nothing it deferred
// run: a stopped re-test dropped the passes it had not flushed (SQA-723).
func SignalContext(parent context.Context) (ctx context.Context, stop context.CancelFunc) {
	ctx, cancel := context.WithCancelCause(parent)
	signals := make(chan os.Signal, 1)
	signal.Notify(signals, os.Interrupt, syscall.SIGTERM)
	go func() {
		select {
		case received := <-signals:
			signal.Stop(signals)
			cancel(SignalError{Signal: received})
		case <-ctx.Done():
		}
	}()
	return ctx, func() {
		signal.Stop(signals)
		cancel(context.Canceled)
	}
}

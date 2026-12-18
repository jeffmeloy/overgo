package processcontrol

import (
	"io"
	"testing"

	"overgo/internal/envsetting"
	"overgo/internal/testcheck"
)

// TestWatchTurnWaitersNotifiesHolder exercises a child waiting on the turn
// itself and on the parts of a shared card. Idle holders wake for either
// priority, but active batches yield only to foreground work.
func TestWatchTurnWaitersNotifiesHolder(t *testing.T) {
	testcheck.SetenvUnlogged(t, envsetting.TurnEnvironment, "")
	testcheck.SetenvUnlogged(t, BackgroundEnvironment, "")
	for _, kind := range []string{"turn", "parts"} {
		for _, priority := range []string{"foreground", "background"} {
			t.Run(kind+"/"+priority, func(t *testing.T) {
				name := sharedCard(t, "watch")
				prefix := ""
				if priority == "background" {
					prefix = testcheck.MachineName("unrelated-attempt")
				}
				claim, wait := "", "waits for the turn "+name
				if kind == "parts" {
					claim, wait = "1", "waits for 48 of the 48 parts"
				}
				testcheck.SetenvUnlogged(t, CardClaimEnvironment, claim)
				const capacity = 48 << 30
				release := testcheck.Must(TakeCard(name, capacity, "holder", io.Discard))(t)
				defer func() { _ = release() }()
				waited := make(chan struct{})
				stop := testcheck.Must(WatchTurnWaiters(func() { close(waited) }))(t)
				defer stop()
				child := takeCard(t, name, capacity, BackgroundEnvironment+"="+prefix)
				child.until(wait)
				if got := testcheck.Must(TurnWaited())(t); got != (priority == "foreground") {
					t.Errorf("active holder would yield to %s on %s: %t", priority, kind, got)
				}
				select {
				case <-waited:
				case <-t.Context().Done():
					t.Fatal("idle holder missed waiter")
				}
				stop()
				// A watcher registered after the wait began must see it as well.
				ready := make(chan struct{})
				testcheck.Must(WatchTurnWaiters(func() { close(ready) }))(t)()
				select {
				case <-ready:
				default:
					t.Error("idle holder missed existing waiter")
				}
				testcheck.NoError(t, release())
				child.until("taken")
				child.says("give")
				child.until("given")
			})
		}
	}
}

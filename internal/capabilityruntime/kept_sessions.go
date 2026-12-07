package capabilityruntime

import (
	"context"
	"fmt"
	"os"
	"sync"

	"overgo/internal/processcontrol"
)

// waiterWatch is this process's one watch for another process waiting for a turn it holds, while a session a request
// left loaded may hold the card (keep).
var waiterWatch = struct {
	sync.Mutex
	stop func()
}{}

// keep leaves a request-scoped session loaded when its request ends, for the next request of its model, rather than
// closing it: each warm Wan request on the Linux scorecard at 948e194a4 had loaded its session again (2.3 to 5.6 s)
// and hashed its 10.6 GiB text encoder again (4.3 s) (warm-sessions-stay-loaded, SQA-648). It holds the card only
// while nothing else needs it: a model about to load takes the card back from the idle sessions (lease), and another
// process waiting for a turn this one holds is given it (watchForWaiters). A session whose process cannot watch is
// retired as its request ends, as every request-scoped session was, saying why.
func (c *ModelSessionDirector[Input, Model, Output]) keep(ctx context.Context, key sessionKey, entry *sessionEntry[Model]) error {
	err := watchForWaiters()
	if err == nil {
		return nil
	}
	fmt.Fprintf(os.Stderr, "capability runtime: %s's session closes as its request ends, since no process waiting for the card could be watched for: %v\n", c.name, err)
	return c.retire(ctx, key, entry, nil)
}

// watchForWaiters arms the process's watch afresh: a watch armed while the process held no turn watches nothing, and
// one that fired is spent. When another process waits for a turn this one holds, every idle session closes, giving the
// card's turn to it, as a render gives it between pictures.
func watchForWaiters() error {
	waiterWatch.Lock()
	defer waiterWatch.Unlock()
	if waiterWatch.stop != nil {
		waiterWatch.stop()
		waiterWatch.stop = nil
	}
	stop, err := processcontrol.WatchTurnWaiters(func() { go giveTheCardBack() })
	if err != nil {
		return err
	}
	waiterWatch.stop = stop
	return nil
}

// giveTheCardBack closes every idle session for a process that waits for the card, saying where they did not close.
func giveTheCardBack() {
	if _, err := ReleaseIdleSessions(context.Background()); err != nil {
		fmt.Fprintf(os.Stderr, "capability runtime: the idle sessions a waiting process needs the card from did not close: %v\n", err)
	}
}

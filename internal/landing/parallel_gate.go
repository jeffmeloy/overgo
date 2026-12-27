package landing

import (
	"context"
	"runtime"
	"strings"
	"time"

	"overgo/internal/processcontrol"
)

// The two full browser runs on 32 processors alongside five uncached
// host packages took 44.7 and 42.6 s. Available memory fell by up to
// 12,468 MiB in the instrumented run. Round that working set up to the
// next power of two. Other widths and unknown budgets remain serial.
func canPairBrowser(width int, budget func(uint64) error) bool {
	return width == 32 && budget(16<<30) == nil
}

// pairBrowser limits the measured schedule to directly affected browser
// changes, after a host verifier. Device work still follows both host suites.
func (l *landing) pairBrowser(ctx context.Context) bool {
	if l.Preflight || l.spent.ModelVerify || ctx.Err() != nil {
		return false
	}
	for _, candidate := range lanesIn(ctx) {
		if candidate.name != "webui" || !candidate.gateOnly {
			continue
		}
		for _, p := range l.paths {
			for _, prefix := range candidate.prefixes {
				if strings.HasPrefix(p, prefix) {
					return canPairBrowser(runtime.GOMAXPROCS(0), processcontrol.CheckMemoryBudget)
				}
			}
		}
	}
	return false
}

type gatePart struct {
	name string
	wall time.Duration
	err  error
}

// Finish both readers before invariants or publication. Send the original
// failure before cancelling its sibling so cancellation cannot displace it.
func runPair(ctx context.Context, host, web func(context.Context) error) [2]gatePart {
	ctx, cancel := context.WithCancelCause(ctx)
	defer cancel(nil)
	done := make(chan gatePart, 2)
	run := func(name string, check func(context.Context) error) {
		begin := time.Now()
		err := check(ctx)
		done <- gatePart{name, time.Since(begin).Round(time.Millisecond), err}
	}
	go run("test", host)
	go run("lanes", web)
	first := <-done
	if first.err != nil {
		cancel(first.err)
	}
	return [2]gatePart{first, <-done}
}

// parallelGate gives host tests their own result maps and log. The browser
// owns the original lane records. Both read the same immutable candidate.
func (l *landing) parallelGate(ctx context.Context) [2]gatePart {
	var diagnostics strings.Builder
	host := &landing{Options: l.Options, tree: l.tree, roots: l.roots, details: map[string]string{}}
	host.Log = &diagnostics
	identity, err := l.treeIdentity(ctx)
	host.identity = func() (string, error) { return identity, err }
	parts := runPair(ctx, host.test, l.lanes)
	if diagnostics.Len() > 0 {
		_, _ = l.Log.Write([]byte(diagnostics.String()))
	}
	l.details["test"] = host.details["test"]
	l.shapeCounts = append(l.shapeCounts, host.shapeCounts...)
	for tags, passed := range host.passed {
		l.keepPassed(tags, passed...)
	}
	return parts
}

package repoanalysis

import (
	"context"
	"path/filepath"
	"sync"

	"overgo/internal/gosyntax"
)

// liveCheckout is the checkout these tests judge, two directories above the package.
var liveCheckout = filepath.Join("..", "..")

// liveTree and liveTreeCmdFirst are the checkout's Go source under internal and cmd, discovered and parsed once for
// every test of the package that judges it whole, in the order each test's reading lists them: fifteen tests had each
// parsed the six thousand files again, about a third of the suite's CPU on every landing
// (fast-gate-readers/shared-tree-analyses).
var (
	liveTree         = sync.OnceValues(func() (gosyntax.Snapshot, error) { return gosyntax.DiscoverGo(liveCheckout, "internal", "cmd") })
	liveTreeCmdFirst = sync.OnceValues(func() (gosyntax.Snapshot, error) { return gosyntax.DiscoverGo(liveCheckout, "cmd", "internal") })
)

// The host's production graph and outside interface names are common to
// all checkout checks. Fixtures and alternate builds have their own reads.
var (
	liveModule  = sync.OnceValues(func() (*moduleLoad, error) { return readModule(context.Background(), liveCheckout, nil) })
	liveOutside = sync.OnceValues(func() (map[string]bool, error) { return outsideMethods(context.Background(), liveCheckout) })
)

// liveDocuments is the checkout's document census (CheckoutDocuments), measured once for every test that reads it.
var liveDocuments = sync.OnceValues(func() ([]TrackedDocument, error) { return CheckoutDocuments(context.Background(), liveCheckout) })

// LiveTree is liveTree for the package's external tests (repoanalysis_test), which the same test binary builds.
func LiveTree() (gosyntax.Snapshot, error) { return liveTree() }

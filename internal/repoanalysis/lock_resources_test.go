package repoanalysis

import (
	"go/scanner"
	"go/token"
	"io/fs"
	"os"
	"path"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"testing"

	"overgo/internal/testcheck"
)

// lockResources are the lock files the production code names, each with the one resource it guards, as one-home's
// inventory of them measured: a lock named by its file, or one a source builds by suffixing ".lock" to a path, named by
// that source. Locks the code takes by a resource's name, through processcontrol, share the one file named by
// resource_shared_windows.go.
var lockResources = map[string]string{
	"gate.lock":                           "a checkout's plan and its publication to the trunk",
	"landing_turn.lock":                   "the trunk, one landing's commit at a time across the worktrees",
	"stop.lock":                           "a checkout's stop record",
	"landing_records.lock":                "a checkout's landing records, landing_waits.json and landing_refusals.json",
	"removal.lock":                        "the removal of leftovers and its receipt",
	"overgodb.lock":                       "nothing any longer: an older store's lock file, which a clone leaves behind",
	"cycle.lock":                          "the measurement cycle's checkout and its state",
	"checker.lock":                        "the checker worktree a landing's gate is built in, at the trunk's commit",
	"lanes.lock":                          "the lanes checkout a closing commit's lanes run in, and the commit they last began at",
	"runner.lock":                         "one lanes runner's directory and the program it runs: held by its start from its making, then by the runner",
	"restoration_run.lock":                "one restoration control run's folder, its journal and builds, and the claims it opens: held by the run's process while it lives",
	"internal/hfhub/download.go:.lock":    "one file a download writes",
	"internal/landing/candidate.go:.lock": "one worktree a landing's stages read its candidate in",
	"internal/landing/gate_temp.go:.lock": "a data root's gate temporary folder: held shared by its users, exclusive by its sweep",
	"internal/overgodb/backup.go:.lock":   "a store backup's destination",
	"internal/overgodb/store.go:.lock":    "one store's journal, segments and checkpoints",
	".res.lock":                           "a Unix machine-wide shared/exclusive resource lock by name",
	".tx.lock":                            "a Unix machine-wide resource transaction lock by name",
	".turn.lock":                          "a Unix machine-wide turn lock by name",
}

// TestEachResourceHasOneLock holds the production code's locks to lockResources: every lock file a source names is
// declared there with the resource it guards, no declared lock is named by nothing, and no two locks guard one
// resource, so a second lock for a resource another already guards, or a lock nothing takes any more, is refused
// rather than waited on.
func TestEachResourceHasOneLock(t *testing.T) {
	t.Parallel()
	named := map[string][]string{}
	for _, tree := range []string{"cmd", "internal"} {
		testcheck.NoError(t, filepath.WalkDir(filepath.Join(checkoutRoot, tree), func(file string, entry fs.DirEntry, err error) error {
			if err != nil || entry.IsDir() || !strings.HasSuffix(file, ".go") || strings.HasSuffix(file, "_test.go") {
				return err
			}
			relative := filepath.ToSlash(testcheck.Must(filepath.Rel(checkoutRoot, file))(t))
			source := testcheck.Must(os.ReadFile(file))(t)
			var words scanner.Scanner
			words.Init(token.NewFileSet().AddFile(file, -1, len(source)), source, nil, 0)
			for _, kind, literal := words.Scan(); kind != token.EOF; _, kind, literal = words.Scan() {
				text, _ := strconv.Unquote(literal)
				if kind != token.STRING || !strings.HasSuffix(text, ".lock") {
					continue
				}
				lock := path.Base(text)
				if lock == ".lock" {
					lock = relative + ":.lock"
				}
				named[lock] = append(named[lock], relative)
			}
			return nil
		}))
	}
	for lock, sources := range named {
		if _, declared := lockResources[lock]; !declared {
			t.Errorf("%s names lock %s, which lockResources does not declare with the resource it guards", strings.Join(slices.Compact(sources), ", "), lock)
		}
	}
	guards := map[string]string{}
	for lock, resource := range lockResources {
		if _, held := named[lock]; !held {
			t.Errorf("lockResources declares %s, which no production source names", lock)
		}
		if other, taken := guards[resource]; taken {
			t.Errorf("%s and %s both guard %s; hold the resource by one", lock, other, resource)
		}
		guards[resource] = lock
	}
}

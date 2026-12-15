package overgodb

import (
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"sync"
	"sync/atomic"
	"testing"

	"overgo/internal/testcheck"
)

// TestCheckpointSetLoadsConcurrently holds the checkpoint loader to loading
// its members, each a binary one, at once, as many as the machine's cores take
// (corepool: a member past them loads on the goroutine that loads the set),
// and judging them in registration order. No read returns until that many members have
// asked for their own, which a loader that takes them one after another never
// reaches; the state it assembles answers as an open does; and with two
// members corrupt the reason names the one registered first, whichever
// finished first.
func TestCheckpointSetLoadsConcurrently(t *testing.T) {
	// Serial: its members take the process's cores, so no test may hold them beside it.
	root := t.TempDir()
	copyScaleCorpus(t, root)
	directory := newestCheckpoints(t, root)
	together := func() func(string) ([]byte, error) {
		atOnce := min(len(projections(new(catalogState))), machineCores(t), runtime.GOMAXPROCS(0))
		var asked sync.WaitGroup
		asked.Add(atOnce)
		var asking atomic.Int64
		return func(name string) ([]byte, error) {
			if asking.Add(1) <= int64(atOnce) {
				asked.Done()
			}
			asked.Wait()
			document, err := os.ReadFile(filepath.Join(directory, name+checkpointExtension))
			if err == nil && !binaryMemberForm(document) {
				t.Errorf("member %s is no binary member", name)
			}
			return document, err
		}
	}

	state, anchor, loaded, reason := loadCheckpointSet(together())
	if !loaded {
		t.Fatalf("complete set refused: %s", reason)
	}
	store := testcheck.Must(OpenReadOnly(root))(t)
	defer store.Close()
	if head, _ := store.Head(); anchor.head != head || catalogDigest(t, state) != catalogDigest(t, store.state) {
		t.Fatalf("set anchored at %s answers differently from the store opened at %s", anchor.head, head)
	}

	for _, name := range []string{"commits", "contents"} {
		path := filepath.Join(directory, name+checkpointExtension)
		document := testcheck.Must(os.ReadFile(path))(t)
		document[len(document)-2] ^= 0xFF
		testcheck.NoError(t, os.WriteFile(path, document, storeFileMode))
	}
	if _, _, loaded, reason := loadCheckpointSet(together()); loaded || !strings.Contains(reason, "contents") {
		t.Fatalf("loaded=%v reason %q, want the set refused for contents", loaded, reason)
	}
}

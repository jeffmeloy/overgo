package plan

import (
	"fmt"
	"os"
	"os/exec"
	"strings"
	"testing"

	"overgo/internal/testcheck"
)

// liveDigestChild names, to a process of this test binary, that it is the child TestCurrentDataDigestRefusesLiveRoot
// starts on a live data root.
const liveDigestChild = "OVERGO_TEST_LIVE_DIGEST_CHILD"

// TestCurrentDataDigestRefusesLiveRoot holds the data digest to dataroot's guard (SQA-725): a test binary built without
// the real-data tags, started with a data root outside the temporary folder, the live one, is refused its digest, where
// cmd/validate's and cmd/loop's untagged tests had walked the live data root.
func TestCurrentDataDigestRefusesLiveRoot(t *testing.T) {
	t.Parallel()
	if os.Getenv(liveDigestChild) != "" {
		// The child says what refused it, nothing where nothing did, and its parent judges what it said.
		_, err := CurrentDataDigest()
		fmt.Printf("refused: %v\n", err)
		return
	}
	// The package's own folder stands for a live root: it is outside the temporary folder, and a guard that walked it
	// would find no data in it.
	live := testcheck.Must(os.Getwd())(t)
	child := exec.Command(os.Args[0], "-test.run=^TestCurrentDataDigestRefusesLiveRoot$")
	child.Env = append(os.Environ(), liveDigestChild+"=1", "OVERGO_DATA_ROOT="+live)
	said := testcheck.Must(child.Output())(t)
	if !strings.Contains(string(said), "refused: dataroot: a test built without the real-data tags opened the live data root") {
		t.Fatalf("an untagged test on the live data root digested it; it said %q", said)
	}
}

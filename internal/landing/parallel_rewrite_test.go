package landing

import (
	"strings"
	"testing"

	"overgo/internal/testcheck"
)

// TestTheParallelRewriteLeavesATestAStringSpellsOut holds the gate's parallel rewrite to the tests a file declares
// (parallel-rewrite-syntax): a rule's fixture, a raw string spelling out tests of another file, had each of its tests
// given a t.Parallel() of its own, which moved every line the fixture pinned and failed the rule's own check at the
// gate (measurements-leave-tests, 2026-12-09). The file's own serial test is still given its line.
func TestTheParallelRewriteLeavesATestAStringSpellsOut(t *testing.T) {
	t.Parallel()
	const fixture = "\nfunc TestInAString(t *testing.T) {\n\twork()\n}\n"
	source := "package p\n\nimport \"testing\"\n\nconst fixture = `" + fixture + "`\n\nfunc TestReal(t *testing.T) {\n\twork()\n}\n"
	want := strings.Replace(source, "func TestReal(t *testing.T) {\n", "func TestReal(t *testing.T) {\n\tt.Parallel()\n", 1)
	if got := string(testcheck.Must(parallelFirst([]byte(source)))(t)); got != want {
		t.Fatalf("the rewrite gave\n%s\nwant\n%s", got, want)
	}
}

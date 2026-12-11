package landing

import (
	"slices"
	"sync"
	"testing"

	"overgo/internal/repoanalysis"
	"overgo/internal/testcheck"
)

// TestTheWebUILaneRunsItsParallelTestsTogether holds a lane's parallel tests to running side by side and the rest one at
// a time after them (SQA-714: the web UI lane ran its 168 browser tests one after another, 6 min 49 s to 8 min 4 s on 8
// of 11 code landings, though 155 run in parallel): each parallel test waits until the other has started, which only
// runs side by side can meet, and the serial test runs alone, once both have ended. The tests that run in parallel are
// those that call t.Parallel() at their own level, wherever in the test (repoanalysis.ParallelTests).
func TestTheWebUILaneRunsItsParallelTestsTogether(t *testing.T) {
	t.Parallel()
	var mu sync.Mutex
	var started, ended []string
	both := make(chan struct{})
	sideBySide(t.Context(), []string{"TestPageA", "TestAlone", "TestPageB"}, []string{"TestPageA", "TestPageB"}, 2, func(test string, _ int) {
		mu.Lock()
		started = append(started, test)
		if test == "TestAlone" && (len(ended) != 2 || len(started) != 3) {
			t.Errorf("the serial test started beside %v, with %v ended; want it alone, after both", started, ended)
		}
		if len(started) == 2 {
			close(both)
		}
		mu.Unlock()
		if test != "TestAlone" {
			<-both
		}
		mu.Lock()
		ended = append(ended, test)
		mu.Unlock()
	})
	if !slices.Equal(ended[2:], []string{"TestAlone"}) {
		t.Fatalf("the tests ended in the order %v; want the two parallel ones, then the serial one", ended)
	}
	source := "package p\n\nimport \"testing\"\n\nfunc TestFirst(t *testing.T) {\n\tt.Parallel()\n}\n\n" +
		"func TestServesItsChild(t *testing.T) {\n\tif child() {\n\t\treturn\n\t}\n\tt.Parallel()\n}\n\nfunc TestAlone(t *testing.T) {\n\tcheck(t)\n}\n"
	if got := testcheck.Must(repoanalysis.ParallelTests(source))(t); !slices.Equal(got, []string{"TestFirst", "TestServesItsChild"}) {
		t.Fatalf("the parallel tests of the fixture are %v; want the two that call t.Parallel() at their own level", got)
	}
}

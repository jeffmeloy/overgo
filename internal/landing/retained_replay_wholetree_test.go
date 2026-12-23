//go:build wholetree

package landing

import (
	"cmp"
	"flag"
	"maps"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"

	"overgo/internal/gitauthority"
	"overgo/internal/plan"
	"overgo/internal/testcheck"
)

// retainedReplay asks, by hand, for the replay of the one rule over the trunk's kept results judged both ways
// (replayRetained): go test -tags wholetree -timeout=0 -v -run TestReachInvariants ./internal/landing -args
// -retained-replay=5 -retained-lane=webui -reach-records=<checkout whose records it reads>. Every lane's results at once
// are judged from some hundreds of commits, which outlasts go test's own ten minutes.
var (
	retainedReplay = flag.Int("retained-replay", 0, "judge every kept lane result at HEAD from its own commit and from the tree it stood at n trunk commits back, which must agree, and report both walls by lane")
	retainedLane   = flag.String("retained-lane", "", "with -retained-replay: the one lane whose results are judged; every lane's where empty")
)

// replayRetained judges every result the trunk keeps of a lane's test at the checkout's HEAD twice, by the rule a
// landing and the re-test read (CurrentTestsAt): from the commit it was kept at, and, where it still held retainedReplay
// trunk commits back, from the tree of that commit as this program's evidence (plan.StoodAt). The two must agree on
// every result: held to a tree and unchanged since is held now, and nothing else is (SQA-975). It reports, a lane, how
// many held each way and what each judgment took, each lane judged alone as a landing that reaches it judges it, so
// the saving is read from the trunk's own records and runs no test.
func replayRetained(t *testing.T, repo string) {
	t.Helper()
	ctx := t.Context()
	trunk := trunkAt(t, cmp.Or(*reachRecords, repo))
	revision := func(name string) string {
		return strings.TrimSpace(string(testcheck.Must(gitauthority.Query(ctx, repo, "rev-parse", "--verify", name))(t)))
	}
	head, back := revision("HEAD"), revision("HEAD~"+strconv.Itoa(*retainedReplay))
	stoodAt := plan.StoodAt{Tree: revision(back + "^{tree}"), Judge: judgedBy()}
	// own are the kept results of each lane's tests as their runs left them, with no evidence since.
	own := map[string]map[string]plan.TestResult{}
	for key, result := range testcheck.Must(plan.ReadTestResults(trunk))(t) {
		if result.Lane == "" || strings.HasPrefix(key, plan.LaneTest("")) || *retainedLane != "" && result.Lane != *retainedLane {
			continue
		}
		if own[result.Lane] == nil {
			own[result.Lane] = map[string]plan.TestResult{}
		}
		result.Stood = plan.StoodAt{}
		own[result.Lane][key] = result
	}
	for _, lane := range slices.Sorted(maps.Keys(own)) {
		// judged are the results of the lane that hold at the commit at, and the wall the judgment of them all took.
		judged := func(at string, results map[string]plan.TestResult) (map[string]bool, time.Duration) {
			started := time.Now()
			current := testcheck.Must(CurrentTestsAt(ctx, repo, at, trunk, results))(t)
			holds := map[string]bool{}
			for key := range results {
				holds[key] = current(lane, moduleRelativePackage(key), key)
			}
			return holds, time.Since(started).Round(time.Millisecond)
		}
		before, _ := judged(back, own[lane])
		stood, standing := map[string]plan.TestResult{}, 0
		for key, result := range own[lane] {
			if before[key] {
				result.Stood = stoodAt
				standing++
			}
			stood[key] = result
		}
		direct, directWall := judged(head, own[lane])
		retained, retainedWall := judged(head, stood)
		held := func(holds map[string]bool) (count int) {
			for _, holding := range holds {
				if holding {
					count++
				}
			}
			return count
		}
		t.Logf("retained replay, lane %s: %d kept results, %d standing %d commits back (%.9s); at %.9s %d hold judged from their commits in %s, %d judged from where they stood in %s",
			lane, len(own[lane]), standing, *retainedReplay, back, head, held(direct), directWall, held(retained), retainedWall)
		for _, key := range slices.Sorted(maps.Keys(direct)) {
			switch {
			case retained[key] && !direct[key]:
				t.Errorf("%s (%s) holds judged from where it stood and is owed judged from its commit %.9s: the evidence credits a change that reaches it", key, lane, own[lane][key].Commit)
			case direct[key] && !retained[key]:
				t.Errorf("%s (%s) is owed judged from where it stood and holds judged from its commit %.9s", key, lane, own[lane][key].Commit)
			}
		}
	}
}

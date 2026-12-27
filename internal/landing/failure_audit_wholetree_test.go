//go:build wholetree

package landing

import (
	"cmp"
	"flag"
	"maps"
	"slices"
	"strings"
	"testing"

	"overgo/internal/gitauthority"
	"overgo/internal/plan"
	"overgo/internal/testcheck"
)

// go test -tags wholetree -count=1 -v ./internal/landing -run '^TestLaneFailureAudit$' -args
// -failure-audit-through=a2640783d -reach-records=<trunk checkout>
var failureAuditThrough = flag.String("failure-audit-through", "", "audit the lane log through this first-parent commit against the passes and reaches still kept at -reach-records")

// auditLaneFailures asks what evidence survives for the pass immediately before each failure. The log
// names no executed blocks. Even a matching function record cannot reconstruct a deleted coverage profile.
func auditLaneFailures(t *testing.T) {
	t.Helper()
	if *reachRecords == "" {
		t.Fatal("name the checkout holding the lane records with -reach-records")
	}
	through := map[string]string{}
	commits := testcheck.Must(gitauthority.Query(t.Context(), *reachRecords, "rev-list", "--first-parent", "--end-of-options", *failureAuditThrough+"^{commit}"))(t)
	for commit := range strings.FieldsSeq(string(commits)) {
		short := commit[:12] // The lane runner logs twelve digits.
		if through[short] != "" {
			t.Fatalf("ambiguous logged commit %s", short)
		}
		through[short] = commit
	}
	log := readLaneLog(t, *reachRecords, through)
	if len(log.failures) == 0 {
		t.Fatal("no failures in the first-parent log prefix")
	}
	trunk := trunkAt(t, *reachRecords)
	results := testcheck.Must(plan.ReadTestResults(trunk))(t)
	reaches := testcheck.Must(plan.ReadTestReach(trunk))(t)
	t.Logf("through %s: %d runs ending at %s, lines 1-%d, %d commits with fail lines (%d named, %d package lines)",
		*failureAuditThrough, log.runs, log.last, log.lines, len(log.failures), log.named, log.packages)

	packageOnly := maps.Clone(log.failures)
	var first, repeated, transitions, same, passHeld, reachHeld, reachMissing, both int
	tests, commitsFailed := map[string]bool{}, map[string]bool{}
	for _, key := range slices.Sorted(maps.Keys(log.results)) {
		history := log.results[key]
		for i, after := range history {
			if !after.failed {
				continue
			}
			delete(packageOnly, after.commit)
			switch {
			case i == 0:
				first++
				continue
			case history[i-1].failed:
				repeated++
				continue
			}
			before := history[i-1].commit
			transitions++
			tests[key], commitsFailed[after.commit] = true, true
			if before == after.commit {
				same++
			}
			prior := through[before]
			pass, reach := results[key].LastPassed().Commit, reaches[key].Commit
			if pass == prior {
				passHeld++
			}
			switch reach {
			case "":
				reachMissing++
			case prior:
				reachHeld++
				if pass == prior {
					both++
				}
			}
			t.Logf("%s %s -> %s: retained pass %.12s, reach %.12s", key, before, after.commit, cmp.Or(pass, "missing"), cmp.Or(reach, "missing"))
		}
	}
	for _, commit := range slices.Sorted(maps.Keys(packageOnly)) {
		t.Logf("%s: %d package failure lines without an attributable test failure", commit, packageOnly[commit])
	}
	t.Logf("%d package-only commits, %d test failures after deduplication (%d first observed, %d after failure, %d after pass, including %d at the same commit)",
		len(packageOnly), first+repeated+transitions, first, repeated, transitions, same)
	t.Logf("%d pass-to-fail transitions across %d tests and %d failing commits: %d retained passes at the prior commit, %d reaches there, %d absent reaches, %d reaches from another commit",
		transitions, len(tests), len(commitsFailed), passHeld, reachHeld, reachMissing, transitions-reachHeld-reachMissing)
	t.Logf("%d of %d transitions lack a retained pass and reach pair for the prior commit. Historical block coverage and false clears cannot be determined from the log and function records.", transitions-both, transitions)
}

func TestLaneFailureAudit(t *testing.T) {
	t.Parallel()
	const records = "loop: the cycle's lanes run at a, which closed a row\n" +
		"run\tp\tTestA\npass\tp\t1s\n" +
		"loop: the cycle's lanes run at b under the runner built at d\n" +
		"fail\tp\tTestA\nfail\tp\t1s\nfail\tp\tTestA\n" +
		"loop: the cycle's lanes run at c\nfail\tp\t1s\n" +
		"loop: the cycle's lanes run at d\npass\tp\tTestA\n"
	log := scanLaneLog(t, strings.NewReader(records), map[string]string{"a": "a", "b": "b", "c": "c"})
	key := plan.PassedTest("p", "TestA")
	want := []loggedResult{{commit: "a"}, {commit: "b", failed: true}}
	if !slices.Equal(log.results[key], want) || log.runs != 3 || log.lines != 9 || log.last != "c" ||
		log.named != 2 || log.packages != 2 || !maps.Equal(log.failures, map[string]int{"b": 3, "c": 1}) {
		t.Fatalf("lane log prefix lost a result or diagnostic: %+v", log)
	}
	full := scanLaneLog(t, strings.NewReader(records), nil)
	if !slices.Equal(full.results[key], append(want, loggedResult{commit: "d"})) {
		t.Fatalf("unbounded replay lost results: %+v", full)
	}
	if *failureAuditThrough != "" {
		auditLaneFailures(t)
	}
}

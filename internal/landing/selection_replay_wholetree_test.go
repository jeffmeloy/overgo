//go:build wholetree

package landing

import (
	"bufio"
	"cmp"
	"flag"
	"fmt"
	"maps"
	"os"
	"path"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"overgo/internal/gitauthority"
	"overgo/internal/gomodule"
	"overgo/internal/plan"
	"overgo/internal/processlock"
	"overgo/internal/testcheck"
)

// selectionReplay asks, by hand, for the replay of the one rule's selection over the last n trunk commits (replaySelection):
// go test -tags wholetree -run TestReachInvariants ./internal/landing -args -selection-replay=300
// -reach-records=<checkout whose records it reads>.
var selectionReplay = flag.Int("selection-replay", 0, "replay the one rule's selection of every lane test over the last n trunk commits: package reach alone, the rule as it stands, and executed reach alone, and every changed result the runners' log holds")

// selectionSplit splits the replay's tallies at a commit: those it descends from, and those since it.
var selectionSplit = flag.String("selection-replay-split", "", "split the replay's tallies into the commits up to this one and those since")

// replayedTest is a lane test the replay judges: its lane, package (./directory), name, the key its result and reach are
// kept under, the wall its last result took, and why its reach is not complete, none where it is.
type replayedTest struct {
	lane, pkg, name, key string
	wall                 time.Duration
	reach                plan.TestReach
	fallback             string
}

// selected is what selected a test at one change under each rule: package reach alone (a), the rule as it stands (b),
// executed reach alone where the test's record is complete (c), and the changed paths that pulled it in under (b).
type selected struct {
	byPackage, today, executed bool
	pulledBy                   []string
}

// changeKinds names the kinds of change the row asks about by what a changed path is: a fixture (a file other than Go
// beneath a Go package, testdata or fixtures/), code a child process runs (a command's main package, or processcontrol,
// which starts and names every child), calibration, a CUDA worker (internal/cuda), and a store read (the store, its test
// readers and the data root). A path may be of no kind; a change is of every kind one of its paths is.
func changeKinds(name string) []string {
	var kinds []string
	directory := path.Dir(name)
	if !strings.HasSuffix(name, ".go") && (strings.HasPrefix(name, "internal/") || strings.HasPrefix(name, "cmd/") || strings.HasPrefix(name, "fixtures/")) {
		kinds = append(kinds, "fixtures")
	}
	if strings.HasSuffix(name, ".go") && (strings.HasPrefix(directory, "cmd/") || strings.HasPrefix(directory, "internal/processcontrol")) {
		kinds = append(kinds, "children")
	}
	if strings.Contains(name, "calibrat") {
		kinds = append(kinds, "calibration")
	}
	if strings.HasPrefix(name, "internal/cuda/") {
		kinds = append(kinds, "cuda-workers")
	}
	if strings.HasPrefix(name, "internal/overgodb") || strings.HasPrefix(name, "internal/dataroot/") || strings.Contains(path.Base(name), "store") {
		kinds = append(kinds, "store-reads")
	}
	return kinds
}

// replaySelection replays, over the last trunk commits (selectionReplay), which lane tests each commit's change would
// have the runner rerun under package reach alone, under the rule as it stands (executed reach where a test's record is
// complete, its lane's package reach where not) and under executed reach alone, the distinct tests and their recorded
// walls each way, each test once across the changes and summed per change, by lane and by kind of change; how many
// lane tests have a complete record and why each other falls back; the ten tests the rule as it stands reran most with
// the path that pulled each in most; and, from the runners' log, every result that changed between two runs of a test,
// with whether executed reach would have selected it: one it would have left current is a miss.
func replaySelection(t *testing.T, repo string, readers census, lanes []lane) {
	t.Helper()
	ctx := t.Context()
	records := cmp.Or(*reachRecords, repo)
	results := testcheck.Must(plan.ReadTestResults(trunkAt(t, records)))(t)
	reaches := testcheck.Must(plan.ReadTestReach(trunkAt(t, records)))(t)
	module := gomodule.Declared(repo)
	discovered := testcheck.Must(discover(repo, readers, lanes...))(t)
	// reachedAlone caches the reach of one path, by lane, which attributes a test to the paths that pulled it in.
	reachedAlone := map[[2]string]reach{}
	alone := func(candidate lane, name string) reach {
		at := [2]string{candidate.name, name}
		got, read := reachedAlone[at]
		if !read {
			got = discovered(candidate, []string{name})
			reachedAlone[at] = got
		}
		return got
	}
	enters := func(got reach, pkg string) bool {
		return got.by != "" && (len(got.packages) == 0 || slices.Contains(got.packages, pkg))
	}
	var tests []replayedTest
	byLane := map[string]lane{}
	for _, candidate := range lanes {
		byLane[candidate.name] = candidate
		for _, pkg := range candidate.packages {
			for _, name := range testcheck.Must(candidate.cycle(nil).Tests(repo, pkg))(t) {
				key := plan.PassedTest(module+"/"+strings.TrimPrefix(pkg, "./"), name)
				test := replayedTest{lane: candidate.name, pkg: pkg, name: name, key: key, wall: results[key].Wall}
				recorded, held := reaches[key]
				test.reach = recorded
				// The re-test's own reason (reachFallback), told apart further where the replay can say more.
				fallback := reachFallback(recorded, held, results[key])
				switch {
				case fallback == fallbackSpawns && plan.TestSpawns(repo, pkg, name):
					test.fallback = "spawns: its own source starts the module's code by a program it does not name"
				case fallback == fallbackSpawns:
					test.fallback = "spawns: a child it started left no coverage its run could read, recorded at " + recorded.Commit[:9]
				case fallback == fallbackNamesNothing && results[key].Inapplicable:
					test.fallback = "names no function: kept declaring itself inapplicable"
				default:
					test.fallback = string(fallback)
				}
				tests = append(tests, test)
			}
		}
	}
	complete := map[string]int{}
	for _, test := range tests {
		if test.fallback == "" {
			complete[test.lane]++
			continue
		}
		t.Logf("fallback %s %s %s (%s): %s", test.lane, test.pkg, test.name, test.wall, test.fallback)
	}
	for _, candidate := range lanes {
		count := len(slices.DeleteFunc(slices.Clone(tests), func(test replayedTest) bool { return test.lane != candidate.name }))
		t.Logf("coverage %s: %d of %d lane tests have a complete record", candidate.name, complete[candidate.name], count)
	}
	// children counts, by lane and how, the tests that start a process of the module's code: through processcontrol's
	// covered child, whose code the record holds, or by a call of their own source the record cannot see.
	children := map[[2]string]int{}
	for _, test := range tests {
		how := ""
		switch {
		case test.fallback == "" && slices.Contains(slices.Collect(test.reach.Functions()), "internal/processcontrol/covered_child.go nameStarted"):
			how = "processcontrol covered child, held by the record"
		case strings.HasPrefix(test.fallback, "spawns: its own source"):
			how = "own source: " + ownStarter(t, repo, test.pkg)
		case strings.HasPrefix(test.fallback, "spawns: a child"):
			how = "a child left no readable coverage"
		}
		if how != "" {
			children[[2]string{test.lane, how}]++
			t.Logf("child %s %s %s: %s", test.lane, test.pkg, test.name, how)
		}
	}
	for _, at := range slices.SortedFunc(maps.Keys(children), func(a, b [2]string) int { return cmp.Or(cmp.Compare(a[0], b[0]), cmp.Compare(a[1], b[1])) }) {
		t.Logf("children %s: %d by %s", at[0], children[at], at[1])
	}
	// judge is the three rules' selection of each test at one change.
	judge := func(changes codeChanges) []selected {
		whole, elsewhere := changes.wholePaths(), slices.Concat(changes.elsewhere, changes.packageLevel)
		reachedWhole, reachedElsewhere := map[string]reach{}, map[string]reach{}
		picks := make([]selected, len(tests))
		for index, test := range tests {
			candidate := byLane[test.lane]
			if _, read := reachedWhole[test.lane]; !read {
				reachedWhole[test.lane], reachedElsewhere[test.lane] = discovered(candidate, whole), discovered(candidate, elsewhere)
			}
			directory := strings.TrimPrefix(test.pkg, "./")
			own := changes.testEntries[directory+" "+test.name]
			pick := selected{byPackage: own || enters(reachedWhole[test.lane], test.pkg)}
			if test.fallback == "" {
				pick.executed = own || !reachStillHolds(test.reach, test.pkg, changes) || len(elsewhere) > 0 && enters(reachedElsewhere[test.lane], test.pkg)
				pick.today = pick.executed
			} else {
				pick.today = pick.byPackage
			}
			if pick.today {
				pick.pulledBy = pulledBy(test, changes, whole, elsewhere, func(name string) bool { return enters(alone(candidate, name), test.pkg) })
			}
			picks[index] = pick
		}
		return picks
	}
	commits := strings.Fields(string(testcheck.Must(gitauthority.Query(ctx, repo, "log", "--first-parent", fmt.Sprintf("-%d", *selectionReplay), "--format=%H", "HEAD"))(t)))
	// tally is one rule's selection under one lane and kind: the distinct tests, and the runs and walls summed per change.
	type tally struct {
		distinct map[string]bool
		runs     int
		wall     time.Duration
	}
	tallies := map[[3]string]*tally{}
	add := func(rule, laneName, kind string, test replayedTest) {
		at := [3]string{rule, laneName, kind}
		if tallies[at] == nil {
			tallies[at] = &tally{distinct: map[string]bool{}}
		}
		tallies[at].distinct[test.key] = true
		tallies[at].runs++
		tallies[at].wall += test.wall
	}
	reruns, pulls := map[string]int{}, map[string]map[string]int{}
	unreadable := 0
	for _, commit := range commits {
		changes, err := changesSince(treeAt{ctx: ctx, root: repo, at: commit, readers: readers, reads: newTreeAt(ctx, repo, commit).reads}, commit+"^1")
		if err != nil {
			unreadable++
			t.Logf("history %.9s: its changes cannot be read, so the runner would run every lane test: %v", commit, err)
			continue
		}
		kinds := []string{"all"}
		for _, name := range changes.paths {
			kinds = append(kinds, changeKinds(name)...)
		}
		if methodSetChanged(t, repo, commit, changes.paths) {
			kinds = append(kinds, "method-set")
		}
		slices.Sort(kinds)
		kinds = slices.Compact(kinds)
		if *selectionSplit != "" {
			span := "since " + *selectionSplit
			if _, err := gitauthority.Query(ctx, repo, "merge-base", "--is-ancestor", commit, *selectionSplit); err == nil {
				span = "to " + *selectionSplit
			}
			for index, kind := range kinds {
				kinds[index] = span + " " + kind
			}
			kinds = append(kinds, "all")
		}
		for index, pick := range judge(changes) {
			test := tests[index]
			for _, kind := range kinds {
				for _, laneName := range []string{test.lane, "every lane"} {
					if pick.byPackage {
						add("a package", laneName, kind, test)
					}
					if pick.today {
						add("b today", laneName, kind, test)
					}
					if pick.executed {
						add("c executed", laneName, kind, test)
					}
				}
			}
			if pick.today {
				reruns[test.key]++
				if pulls[test.key] == nil {
					pulls[test.key] = map[string]int{}
				}
				for _, name := range pick.pulledBy {
					pulls[test.key][name]++
				}
			}
		}
	}
	t.Logf("history %d commits, %d whose changes could not be read", len(commits), unreadable)
	for _, at := range slices.SortedFunc(maps.Keys(tallies), func(a, b [3]string) int {
		return cmp.Or(cmp.Compare(a[1], b[1]), cmp.Compare(a[2], b[2]), cmp.Compare(a[0], b[0]))
	}) {
		got := tallies[at]
		var wall time.Duration
		for key := range got.distinct {
			wall += results[key].Wall
		}
		t.Logf("selection %s | %s | %s: %d distinct tests (%s), %d runs summed per change (%s)", at[1], at[2], at[0], len(got.distinct), wall.Round(time.Second), got.runs, got.wall.Round(time.Second))
	}
	keys := slices.SortedFunc(maps.Keys(reruns), func(a, b string) int { return cmp.Or(cmp.Compare(reruns[b], reruns[a]), cmp.Compare(a, b)) })
	for _, key := range keys[:min(len(keys), 10)] {
		top := slices.SortedFunc(maps.Keys(pulls[key]), func(a, b string) int { return cmp.Or(cmp.Compare(pulls[key][b], pulls[key][a]), cmp.Compare(a, b)) })
		var named []string
		for _, name := range top[:min(len(top), 3)] {
			named = append(named, fmt.Sprintf("%s (%d)", name, pulls[key][name]))
		}
		index := slices.IndexFunc(tests, func(test replayedTest) bool { return test.key == key })
		t.Logf("rerun %s (%s, %s): %d of %d commits; pulled in by %s", key, tests[index].lane, cmp.Or(tests[index].fallback, "complete"), reruns[key], len(commits), strings.Join(named, ", "))
	}
	replayChangedResults(t, repo, records, readers, tests, func(test replayedTest, changes codeChanges) (bool, bool) {
		whole, elsewhere := changes.wholePaths(), slices.Concat(changes.elsewhere, changes.packageLevel)
		candidate := byLane[test.lane]
		own := changes.testEntries[strings.TrimPrefix(test.pkg, "./")+" "+test.name]
		executed := own || !reachStillHolds(test.reach, test.pkg, changes) || len(elsewhere) > 0 && enters(discovered(candidate, elsewhere), test.pkg)
		return own || enters(discovered(candidate, whole), test.pkg), executed
	})
}

// methodSetChanged says the commit changes a method set of a package of the module's code (methodSetChanges): a method
// added, removed or whose signature changed, in a Go file other than a test's.
func methodSetChanged(t *testing.T, repo, commit string, paths []string) bool {
	t.Helper()
	before, after := map[string]map[string][]byte{}, map[string]map[string][]byte{}
	for _, name := range paths {
		if !strings.HasSuffix(name, ".go") || strings.HasSuffix(name, "_test.go") {
			continue
		}
		directory := path.Dir(name)
		for _, side := range []struct {
			at    string
			files map[string]map[string][]byte
		}{{commit + "^1", before}, {commit, after}} {
			if side.files[directory] == nil {
				side.files[directory] = map[string][]byte{}
			}
			source, _ := gitauthority.Query(t.Context(), repo, "show", side.at+":"+name)
			side.files[directory][name] = source
		}
	}
	changed, err := methodSetChanges(before, after, map[string]string{})
	return err == nil && len(changed) > 0
}

// ownStarter names how the test files of the package directory pkg start a process by their own call: exec of the
// test binary (os.Args[0] or os.Executable), of go, or of another program the call does not name.
func ownStarter(t *testing.T, repo, pkg string) string {
	t.Helper()
	var held strings.Builder
	files := testcheck.Must(filepath.Glob(filepath.Join(repo, strings.TrimPrefix(pkg, "./"), "*_test.go")))(t)
	for _, file := range files {
		held.Write(testcheck.Must(os.ReadFile(file))(t))
	}
	source := held.String()
	switch {
	case strings.Contains(source, "os.Args[0]") || strings.Contains(source, "os.Executable()"):
		return "exec of the test binary"
	case strings.Contains(source, `"go",`) || strings.Contains(source, `"go")`):
		return "exec of go"
	}
	return "exec of another program"
}

// outcome names a logged result.
func outcome(failed bool) string {
	if failed {
		return "fail"
	}
	return "pass"
}

// pulledBy are the changed paths that select test under the rule as it stands: for a complete record, the files of the
// functions it executed that changed, the paths of each package of its reach that changed at its level, its own test
// files, and the paths outside a package or at a package's level its lane's reach takes to its package; for any other,
// each path whose package reach alone enters its package (enters).
func pulledBy(test replayedTest, changes codeChanges, whole, elsewhere []string, enters func(name string) bool) []string {
	directory := strings.TrimPrefix(test.pkg, "./")
	found := map[string]bool{}
	if test.fallback != "" {
		for _, name := range whole {
			if enters(name) {
				found[name] = true
			}
		}
		return slices.Sorted(maps.Keys(found))
	}
	if changes.testPackages[directory] || changes.testEntries[directory+" "+test.name] {
		for _, name := range changes.paths {
			if path.Dir(name) == directory && strings.HasSuffix(name, "_test.go") {
				found[name] = true
			}
		}
	}
	for function := range test.reach.Functions() {
		file, _, _ := strings.Cut(function, " ")
		switch {
		case changes.functions[function]:
			found[file] = true
		case changes.packages[path.Dir(file)]:
			for _, name := range changes.paths {
				if path.Dir(name) == path.Dir(file) {
					found[name] = true
				}
			}
		}
	}
	for _, name := range elsewhere {
		if enters(name) {
			found[name] = true
		}
	}
	if len(found) == 0 {
		// A function a changed name's user made changed (nameUsers) lies in a file the diff need not list.
		for function := range test.reach.Functions() {
			if changes.functions[function] {
				file, _, _ := strings.Cut(function, " ")
				found[file+" (uses a changed name)"] = true
			}
		}
	}
	return slices.Sorted(maps.Keys(found))
}

// loggedResult is one result the runners' log holds of a lane test: the commit its run was at and whether it failed.
type loggedResult struct {
	commit string
	failed bool
}

// loggedResults reads the runners' log at records (processlock.LanesLog): each test's results in the order logged, from
// each run's line naming the commit the cycle's lanes run at, and a test's own pass or fail line or, where it logged none,
// its run line and the package's pass or fail line that follows it at once; a result logged again at the same commit with the same outcome, as a run's summary repeats it, is
// read once.
func loggedResults(t *testing.T, records string) map[string][]loggedResult {
	t.Helper()
	file := testcheck.Must(os.Open(processlock.LanesLog.Path(testcheck.Must(processlock.TrunkOf(t.Context(), records))(t))))(t)
	defer func() { _ = file.Close() }()
	logged := map[string][]loggedResult{}
	var commit, running, runningPackage string
	lines := bufio.NewScanner(file)
	lines.Buffer(make([]byte, 1<<20), 1<<24)
	for lines.Scan() {
		line := lines.Text()
		if _, after, found := strings.Cut(line, " the cycle's lanes run at "); found && strings.HasPrefix(line, "loop: ") {
			commit, _, _ = strings.Cut(after, " ")
			commit = strings.TrimSuffix(commit, ",")
			running = ""
			continue
		}
		fields := strings.Split(line, "\t")
		switch {
		case len(fields) >= 3 && fields[0] == "run" && strings.HasPrefix(fields[2], "Test"):
			running, runningPackage = fields[2], fields[1]
			continue
		case len(fields) >= 3 && (fields[0] == "pass" || fields[0] == "fail") && commit != "" && (strings.HasPrefix(fields[2], "Test") || running != "" && fields[1] == runningPackage):
			// A test's own line names it, and the package's line after its run line names the test that run ran.
			key := plan.PassedTest(fields[1], running)
			if strings.HasPrefix(fields[2], "Test") {
				key = plan.PassedTest(fields[1], fields[2])
			}
			result := loggedResult{commit: commit, failed: fields[0] == "fail"}
			if held := logged[key]; len(held) == 0 || held[len(held)-1] != result {
				logged[key] = append(logged[key], result)
			}
		}
		if len(fields) >= 2 && (fields[0] == "pass" || fields[0] == "fail" || fields[0] == "run") {
			running = ""
		}
	}
	testcheck.Must(0, lines.Err())(t)
	return logged
}

// replayChangedResults judges every result the runners' log holds that differs from the test's result before it, or
// fails: whether executed reach, over the changes between the two runs' commits, would have selected the test, and
// package reach. A changed result executed reach would have left current is a miss, logged with the commits, the test
// and what it is: the same commit run twice (no change of code selects it; the machine, the data or the test itself
// changed its result), or a change neither rule selects (outside code), or one only package reach selects.
func replayChangedResults(t *testing.T, repo, records string, readers census, tests []replayedTest, selects func(replayedTest, codeChanges) (byPackage, executed bool)) {
	t.Helper()
	ctx := t.Context()
	logged := loggedResults(t, records)
	byKey := map[string]replayedTest{}
	for _, test := range tests {
		byKey[test.key] = test
	}
	full := map[string]string{}
	resolve := func(short string) (string, bool) {
		if long, read := full[short]; read {
			return long, long != ""
		}
		listed, err := gitauthority.Query(ctx, repo, "rev-parse", "--verify", "--quiet", short+"^{commit}")
		full[short] = strings.TrimSpace(string(listed))
		return full[short], err == nil && full[short] != ""
	}
	pairs := map[[2]string]codeChanges{}
	var events, sameCommit, unknown, missing, selectedExecuted, packageOnly, neither, unrecorded int
	for _, key := range slices.Sorted(maps.Keys(logged)) {
		test, lane := byKey[key]
		history := logged[key]
		for index := 1; index < len(history); index++ {
			before, after := history[index-1], history[index]
			if !after.failed && before.failed == after.failed {
				continue
			}
			events++
			switch {
			case !lane:
				unknown++
				continue
			case test.fallback != "":
				unrecorded++
				continue
			case before.commit == after.commit:
				sameCommit++
				t.Logf("changed result %s at %s: %s -> %s at the same commit, which no change of code selects", key, after.commit, outcome(before.failed), outcome(after.failed))
				continue
			}
			from, fromKnown := resolve(before.commit)
			to, toKnown := resolve(after.commit)
			if !fromKnown || !toKnown {
				missing++
				continue
			}
			at := [2]string{from, to}
			changes, read := pairs[at]
			if !read {
				var err error
				changes, err = changesSince(treeAt{ctx: ctx, root: repo, at: to, readers: readers, reads: newTreeAt(ctx, repo, to).reads}, from)
				if err != nil {
					missing++
					continue
				}
				pairs[at] = changes
			}
			byPackage, executed := selects(test, changes)
			switch {
			case executed:
				selectedExecuted++
			case byPackage:
				packageOnly++
				t.Logf("MISS %s %.9s..%.9s: %s -> %s; package reach selects it, executed reach leaves it current", key, from, to, outcome(before.failed), outcome(after.failed))
			default:
				neither++
				t.Logf("changed result %s %.9s..%.9s: %s -> %s; neither rule selects it (no change of code it executed or its package's reach)", key, from, to, outcome(before.failed), outcome(after.failed))
			}
		}
	}
	t.Logf("changed results: %d logged (a failure, or a pass after a failure); %d of tests the lanes no longer hold, %d of tests with no complete record, %d at the same commit, %d whose commits cannot be read; of the rest executed reach selects %d, package reach alone %d (misses), neither %d",
		events, unknown, unrecorded, sameCommit, missing, selectedExecuted, packageOnly, neither)
}

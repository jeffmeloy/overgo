package landing

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"overgo/internal/plan"
	"overgo/internal/processlock"
	"overgo/internal/testcheck"
)

// thisJudge is the digest of the running program, by which a kept result's evidence names the program that judged it.
func thisJudge(t *testing.T) string {
	t.Helper()
	digest := sha256.Sum256(testcheck.Must(os.ReadFile(testcheck.Must(os.Executable())(t)))(t))
	return hex.EncodeToString(digest[:])
}

// keptRecord reads the record of results trunk keeps as it is written: the record whole, and its tests' entries.
func keptRecord(t *testing.T, trunk processlock.Trunk) (map[string]json.RawMessage, map[string]map[string]any) {
	t.Helper()
	var record map[string]json.RawMessage
	testcheck.NoError(t, json.Unmarshal(testcheck.Must(os.ReadFile(processlock.TestResults.Path(trunk)))(t), &record))
	var tests map[string]map[string]any
	testcheck.NoError(t, json.Unmarshal(record["tests"], &tests))
	return record, tests
}

// stoodAt writes, in the record trunk keeps, that the results under keys stood at tree as the program judge found
// them, as a landing that found them current writes it, and gives the results back as the rule reads them.
func stoodAt(t *testing.T, trunk processlock.Trunk, tree, judge string, keys ...string) map[string]plan.TestResult {
	t.Helper()
	record, tests := keptRecord(t, trunk)
	for _, key := range keys {
		if tests[key] == nil {
			t.Fatalf("the record keeps no result of %s", key)
		}
		tests[key]["stood"] = map[string]string{"tree": tree, "judge": judge}
	}
	record["tests"] = testcheck.Must(json.Marshal(tests))(t)
	testcheck.NoError(t, os.WriteFile(processlock.TestResults.Path(trunk), testcheck.Must(json.Marshal(record))(t), 0o600))
	return testcheck.Must(plan.ReadTestResults(trunk))(t)
}

// TestRetainedAndExecutedReachAgree holds the rule over kept results to one answer however it reads a result's
// changes (SQA-975: a landing whose change reached the web UI lane read six commits' changes, the oldest 385 behind, to
// find 182 browser passes current, 21 s of replay and 13 s of a landing that then ran nothing).
//   - each row of the package-level table (levelRows) owes the same tests judged from the commit the passes were kept
//     at and from the tree a landing found them standing at since
//   - a cycle cell judged by what its run executed (ExecutionHolds) answers alike from both, never runs a test the rule
//     calls current, and leaves the same paths to its build's closure
//   - a result is judged from where this program found it standing: a change before that tree is not read again, and
//     one after it is
//   - where another program found it standing is no evidence, so it is judged from its own commit
//   - where git no longer holds the tree it stood at, it is judged from its own commit, neither credited nor run
//   - a landing that finds its lane's passes current keeps the tree it judged as theirs, under this program's digest
func TestRetainedAndExecutedReachAgree(t *testing.T) {
	fixture := newLevelFixture(t)
	root, git, trunk := fixture.root, fixture.git, trunkAt(t, fixture.root)
	var keys []string
	for directory, tests := range fixture.executed {
		for test := range tests {
			keys = append(keys, fixture.key(directory, test))
		}
	}
	// A commit past the passes' own that owes no test: where a landing found every one of them standing.
	testcheck.WriteTextFile(t, root, "internal/table/testdata/stray.json", "{}\n")
	git("add", "-A")
	git("commit", "-q", "-m", "a fixture nothing reads")
	stood := git("rev-parse", "HEAD^{tree}")
	direct := testcheck.Must(plan.ReadTestResults(trunk))(t)
	retained := stoodAt(t, trunk, stood, thisJudge(t), keys...)
	reaches := testcheck.Must(plan.ReadTestReach(trunk))(t)
	for _, row := range levelRows() {
		t.Run(row.name, func(t *testing.T) {
			fixture.change(t, row)
			for from, results := range map[string]map[string]plan.TestResult{"the commit it was kept at": direct, "the tree it stood at": retained} {
				current := testcheck.Must(CurrentTestsAt(t.Context(), root, "", trunk, results))(t)
				if owed := fixture.owed(current); !slices.Equal(owed, row.owed) {
					t.Errorf("judged from %s the change makes %v owed; want %v", from, owed, row.owed)
				}
			}
			judge := ExecutionHolds(t.Context(), root)
			for from, base := range map[string]string{"the commit it was kept at": fixture.base, "the tree it stood at": stood} {
				var cell []string
				for directory, tests := range fixture.executed {
					for test := range tests {
						holds, built, err := judge("", base, reaches[fixture.key(directory, test)])
						if err != nil || !slices.Equal(built, row.built) && len(built)+len(row.built) > 0 {
							t.Errorf("judged from %s the cell of %s leaves %v to its build (%v); want %v", from, test, built, err, row.built)
						}
						if !holds {
							cell = append(cell, test)
						}
					}
				}
				if slices.Sort(cell); !slices.Equal(cell, row.cell) {
					t.Errorf("judged from %s the cells of %v run again; want %v", from, cell, row.cell)
				}
				for _, test := range cell {
					if !slices.Contains(row.owed, test) {
						t.Errorf("the cell of %s runs again for a change the rule calls its pass current across", test)
					}
				}
			}
		})
	}

	// The evidence itself, over one pass: TestVersion's, which executed Version, changed here in a commit.
	version := fixture.key("internal/kernel", "TestVersion")
	changed := strings.Replace(levelCode, "func Version() int { return 1 }", "func Version() int { return 2 }", 1)
	testcheck.WriteTextFile(t, root, levelKernel, changed)
	git("commit", "-q", "-a", "-m", "what TestVersion executed")
	after := git("rev-parse", "HEAD^{tree}")
	load := fixture.key("internal/kernel", "TestLoad")
	current := func(results map[string]plan.TestResult, key string) bool {
		t.Helper()
		return testcheck.Must(CurrentTestsAt(t.Context(), root, "", trunk, results))(t)("cuda", "./internal/kernel", key)
	}
	if current(direct, version) || !current(direct, load) {
		t.Fatal("judged from their commit, the pass that executed the changed function is current or the one that did not is owed")
	}
	if current(stoodAt(t, trunk, stood, thisJudge(t), version), version) {
		t.Error("the pass is current across a change to the function it executed made since the tree it stood at")
	}
	held := stoodAt(t, trunk, after, thisJudge(t), version)
	if !current(held, version) {
		t.Error("the pass is judged again across a change made before the tree this program found it standing at; want the changes since that tree alone")
	}
	testcheck.WriteTextFile(t, root, levelKernel, strings.Replace(changed, "return 2 }", "return 3 }", 1))
	if current(held, version) {
		t.Error("the pass is current across a change to the function it executed made in the folder since the tree it stood at")
	}
	git("checkout", "-q", "--", ".")
	if current(stoodAt(t, trunk, after, strings.Repeat("0", sha256.Size*2), version), version) {
		t.Error("the pass is current by where another program found it standing; want it judged from its own commit")
	}
	// A tree git holds no longer is no evidence and no reason to run a test: each is judged from its own commit.
	if pruned := stoodAt(t, trunk, strings.Repeat("0", len(after)), thisJudge(t), version, load); current(pruned, version) || !current(pruned, load) {
		t.Error("said to stand at a tree git does not hold, the pass that executed the changed function is current or the one that did not is owed; want each judged from its own commit")
	}

	// A landing whose change reaches the web UI lane and leaves its browser test's pass current keeps where it stood.
	testcheck.NoError(t, os.MkdirAll(filepath.Join(os.Getenv("OVERGO_DATA_ROOT"), "overgodb-store"), 0o700))
	ctx := withLanes(t.Context(), []lane{pageLane})
	landed := newCheckedFixture(t, map[string]string{"internal/p/p.go": pageSource("base"), "internal/p/page_test.go": pageTest}, shippedCheck)
	land := func(reference, answer string) string {
		t.Helper()
		landed.write("internal/p/p.go", pageSource(answer))
		var said strings.Builder
		if _, err := Run(ctx, Options{Repo: landed.repo, Ref: reference, Log: &said,
			Message: []byte("Change the fixture\n\nCause: the fixture needs a change.\nPredicted effect: first-output holds.\n")}); err != nil {
			t.Fatalf("the landing of %s was refused: %v\n%s", reference, err, said.String())
		}
		return said.String()
	}
	land("row/do", "shipped")
	page := plan.PassedTest("fixture/internal/p", "TestWebUIBrowserPage")
	ran := testcheck.Must(plan.ReadTestResults(trunkAt(t, landed.repo)))(t)[page]
	if _, tests := keptRecord(t, trunkAt(t, landed.repo)); ran.Commit == "" || tests[page]["stood"] != nil {
		t.Fatalf("the landing that ran the browser test kept %+v, standing at %v; want its pass at the landed commit and nowhere since", ran, tests[page]["stood"])
	}
	landed.commitPlan(rowPlan([2]string{"next", "grep -q again internal/p/p.go"}))
	if said := land("row/next", "shipped again"); !strings.Contains(said, "skipped webui") {
		t.Fatalf("the landing of a change the browser test did not run did not skip the lane:\n%s", said)
	}
	_, tests := keptRecord(t, trunkAt(t, landed.repo))
	// The tree judged is the candidate's: the commit it landed as holds the plan's advance besides, which no stage judged.
	kept, _ := tests[page]["stood"].(map[string]any)
	tree, _ := kept["tree"].(string)
	if tree == "" || kept["judge"] != thisJudge(t) || tests[page]["commit"] != ran.Commit {
		t.Fatalf("the landing that found the browser test's pass current kept it at %v standing at %v; want it at %s standing at the tree judged, by this program %s",
			tests[page]["commit"], tests[page]["stood"], ran.Commit, thisJudge(t))
	}
	if beyond := landed.git("diff", "--name-only", tree, "HEAD"); beyond != plan.Path {
		t.Errorf("the tree the pass stood at differs from the landed commit in %q; want the plan alone", beyond)
	}
}

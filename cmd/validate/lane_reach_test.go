package main

import (
	"errors"
	"io"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"

	"overgo/internal/landing"
	"overgo/internal/plan"
	"overgo/internal/processlock"
	"overgo/internal/testcheck"
)

// TestRetestPackagesAdvanceAcrossLanes follows the oldest owed passes
// through four re-tests under continuous changes. The models lane's
// recent importer must give way to the older package that put its lane first.
func TestRetestPackagesAdvanceAcrossLanes(t *testing.T) {
	t.Parallel()
	root, _ := fixtureRepository(t)
	trunk := testcheck.Must(processlock.TrunkOf(t.Context(), root))(t)
	testcheck.WriteTextFile(t, root, "go.mod", "module overgo\n\ngo 1.26\n")
	const source = "package fixture\n"
	testcheck.WriteTextFile(t, root, "core/value.go", source+"const Version = 0\n")
	const check = "TestCheck"
	packages := []string{"modelsold", "journey", "host", "cuda", "modelshot"}
	for _, pkg := range packages {
		imports := ""
		if pkg == "modelshot" {
			imports = "import _ \"overgo/core\"\n"
		}
		testcheck.WriteTextFile(t, root, pkg+"/fixture.go", source+imports)
		testcheck.WriteTextFile(t, root, pkg+"/fixture_test.go", source+"import \"testing\"\nfunc "+check+"(t *testing.T) {}\n")
	}
	base := commitFixture(t, root, "the passed lane fixtures")
	results := map[string]plan.TestResult{}
	for i, pkg := range packages {
		results[testKey("./"+pkg, check)] = plan.TestResult{Commit: base, Ended: time.Unix(int64(i+1), 0)}
	}
	testcheck.NoError(t, plan.RecordEachTestResult(trunk, results))
	suites := []landing.CycleLane{
		{Name: "models", Command: []string{"test"}, Packages: []string{"./modelshot", "./modelsold"}},
		{Name: "journey", Command: []string{"test"}, Packages: []string{"./journey"}},
		{Name: "host", Command: []string{"test"}, Packages: []string{"./host"}},
		{Name: "cuda", Command: []string{"test"}, Packages: []string{"./cuda"}},
	}
	for round, pkg := range packages[:4] {
		testcheck.WriteTextFile(t, root, "core/value.go", source+"const Next = "+strconv.Quote(pkg)+"\n")
		head := commitFixture(t, root, "move the re-test at "+pkg)
		selected := Plan{Suites: suites, LanesKept: trunk, Standing: func(_, _, _ string) landing.Standing {
			return landing.Standing{}
		}}
		yieldAfterTest(&selected)
		if err := executeRun(t.Context(), io.Discard, root, "", nil, selected, scopeLanes); err == nil || !strings.Contains(err.Error(), "yielded before finishing") {
			t.Fatalf("re-test of %s returned %v, want a partial sweep", pkg, err)
		}
		kept := testcheck.Must(plan.ReadTestResults(trunk))(t)
		for i, name := range packages {
			key := testKey("./"+name, check)
			want := (i == 0) == (round%2 == 0)
			if ran := kept[key].Commit == head; ran != want {
				t.Fatalf("round %d: %s ran %t, want %t", round, key, ran, want)
			}
		}
	}
}

// laneReachFixture builds a self-contained synthetic module tree for cycle-lane
// reach tests so ordinary cmd/validate runs never walk the live checkout
// (SQA-596).
func laneReachFixture(t *testing.T) string {
	t.Helper()
	root, _ := fixtureRepository(t)
	for name, content := range map[string]string{
		"go.mod":                                  "module overgo\n\ngo 1.26\n",
		"internal/latentimage/rotary_joint.go":    "package latentimage\n",
		"internal/latentimage/checkpoint_test.go": "//go:build modeltest\n\npackage latentimage\n\nimport \"testing\"\n\nfunc TestCheckpoint(t *testing.T) { t.Log(\"fixtures/moss/checkpoint.json\") }\n",
		"internal/mediacapability/cap.go":         "package mediacapability\n\nimport _ \"overgo/internal/latentimage\"\n",
		"internal/mediacapability/cap_test.go":    "//go:build modeltest\n\npackage mediacapability\n\nimport \"testing\"\n\nfunc TestCap(t *testing.T) {}\n",
		"internal/seq2seq/seq2seq.go":             "package seq2seq\n",
		"internal/seq2seq/needle_test.go":         "//go:build modeltest\n\npackage seq2seq\n\nimport \"testing\"\n\nfunc TestNeedle(t *testing.T) { t.Log(\"fixtures/needle_upstream_calls.json\") }\n",
		"internal/overgodb/store.go":              "package overgodb\n",
		"internal/overgodb/long_test.go":          "//go:build integration\n\npackage overgodb\n\nimport \"testing\"\n\nfunc TestLongStoreLifecycles(t *testing.T) {}\n",
		"internal/audioparity/audio.go":           "package audioparity\n",
		"internal/server/server.go":               "package server\n",
		"cmd/server/main.go":                      "package main\n\nfunc main() {}\n",
		"fixtures/needle_upstream_calls.json":     "{}\n",
		"fixtures/moss/checkpoint.json":           "{}\n",
		"docs/plan.json":                          "{}\n",
		"docs/sqa_findings.json":                  "{}\n",
	} {
		testcheck.WriteTextFile(t, filepath.Join(root, filepath.Dir(name)), filepath.Base(name), content, 0o600)
	}
	return root
}

// dataAt is a data root whose digest is digest, as the one rule reads it (landing.StillHolds).
func dataAt(digest string) func() (string, error) {
	return func() (string, error) { return digest, nil }
}

// TestALaneTestRunsAgainOnlyWhenWhatItReadsChanged holds a close's run of the
// lanes to each test's own last result and external data identity
// (lanes-record, SQA-631): a result of the models lane kept at a commit since
// which only the plan changed with matching external data still holds, a
// failure as a pass (SQA-679: the failure stands, and the rule over passes
// takes it, being no pass); one whose code or external data changed, that has
// no result, or that cannot be diffed does not; a lane run whole follows the
// same rule.
func TestALaneTestRunsAgainOnlyWhenWhatItReadsChanged(t *testing.T) {
	t.Parallel()
	root := laneReachFixture(t)
	const digest = "sha256:current"
	results := map[string]plan.TestResult{
		testKey("./internal/latentimage", "TestQuiet"):      {Commit: "plan-only", DataDigest: digest},
		testKey("./internal/latentimage", "TestStaleData"):  {Commit: "plan-only", DataDigest: "sha256:older"},
		testKey("./internal/latentimage", "TestReached"):    {Commit: "moss-changed", DataDigest: digest},
		testKey("./internal/latentimage", "TestFailed"):     {Commit: "plan-only", DataDigest: digest, Failed: true},
		testKey("./internal/latentimage", "TestUnreadable"): {Commit: "pruned", DataDigest: digest},
		testKey("", "model-journey"):                        {Commit: "plan-only", DataDigest: digest},
	}
	current := landing.StillHolds(t.Context(), root, results, dataAt(digest), func(base string) ([]string, error) {
		switch base {
		case "plan-only":
			return []string{"docs/plan.json"}, nil
		case "moss-changed":
			return []string{"internal/latentimage/rotary_joint.go"}, nil
		}
		return nil, errors.New("unknown revision")
	}, nil, nil)
	for test, reason := range map[string]string{
		"TestQuiet": "", "TestStaleData": "data digest changed", "TestReached": "internal/latentimage/rotary_joint.go",
		"TestFailed": "", "TestUnreadable": "unknown revision", "TestMissing": "unknown, no previous result",
	} {
		got := current("models", "./internal/latentimage", testKey("./internal/latentimage", test))
		if got.Holds != (reason == "") || !strings.Contains(got.Due, reason) || got.Holds && got.Due != "" {
			t.Errorf("the models lane's %s got %+v, want reason %q", test, got, reason)
		}
	}
	if held := current("model-journey", "", testKey("", "model-journey")).Holds; !held {
		t.Error("model-journey, passed at a commit since which only the plan changed with matching data digest, is run again; want it left out")
	}
	// Changing external data invalidates the whole-lane pass even with no code diff.
	stale := landing.StillHolds(t.Context(), root, results, dataAt("sha256:changed"), func(string) ([]string, error) {
		return []string{"docs/plan.json"}, nil
	}, nil, nil)
	if held := stale("model-journey", "", testKey("", "model-journey")).Holds; held {
		t.Error("model-journey stayed current after external data digest changed; want it run again")
	}
}

// TestARepositoryDataFileReachesTheLanesThatReadIt holds a close's lanes to
// the checks that read a changed data file beneath no Go package
// (lanes-fixtures), read on a fixture tree (SQA-596, SQA-631): a change to
// fixtures/needle_upstream_calls.json reaches models' ./internal/seq2seq, a
// change to fixtures/moss/checkpoint.json reaches models' ./internal/latentimage
// and not ./internal/mediacapability, and neither reaches model-journey.
func TestARepositoryDataFileReachesTheLanesThatReadIt(t *testing.T) {
	t.Parallel()
	root := laneReachFixture(t)
	needle, moss := "fixtures/needle_upstream_calls.json", "fixtures/moss/checkpoint.json"
	since := func(string) ([]string, error) { return []string{needle, moss}, nil }
	results := map[string]plan.TestResult{}
	for _, kept := range []string{testKey("./internal/seq2seq", "TestNeedle"), testKey("./internal/latentimage", "TestCheckpoint"),
		testKey("./internal/mediacapability", "TestCap"), testKey("", "model-journey")} {
		results[kept] = plan.TestResult{Commit: "before"}
	}
	current := landing.StillHolds(t.Context(), root, results, dataAt(""), since, nil, nil)
	for _, check := range []struct {
		pkg, test, path string
	}{{"./internal/seq2seq", "TestNeedle", needle}, {"./internal/latentimage", "TestCheckpoint", moss}, {"./internal/mediacapability", "TestCap", ""}} {
		got := current("models", check.pkg, testKey(check.pkg, check.test))
		if got.Holds != (check.path == "") || !strings.Contains(got.Due, check.path) {
			t.Errorf("%s got %+v, want only its own changed input %q", check.test, got, check.path)
		}
	}
	if held := current("model-journey", "", testKey("", "model-journey")).Holds; !held {
		t.Error("model-journey's pass is not current after fixtures none of its packages reads changed; want it left current")
	}
}

// TestADeletedFixtureRunsItsReaderAgain holds a close's lanes to a fixture
// deleted since a pass (SQA-415): seq2seq's pass in models is not current when
// fixtures/needle_upstream_calls.json was deleted while its test still names
// it, and stays current when an unnamed file was deleted.
func TestADeletedFixtureRunsItsReaderAgain(t *testing.T) {
	t.Parallel()
	root, _ := fixtureRepository(t)
	for name, content := range map[string]string{
		"go.mod":                      "module fixture\n\ngo 1.26\n",
		"internal/seq2seq/seq2seq.go": "// Package seq2seq is a fixture.\npackage seq2seq\n",
		"internal/seq2seq/needle_test.go": "//go:build modeltest\n\npackage seq2seq\n\nimport \"testing\"\n\n" +
			"func TestNeedle(t *testing.T) { t.Log(\"fixtures/needle_upstream_calls.json\") }\n",
	} {
		testcheck.WriteTextFile(t, filepath.Join(root, filepath.Dir(name)), filepath.Base(name), content, 0o600)
	}
	key := testKey("./internal/seq2seq", "TestNeedle")
	current := func(deleted string) bool {
		t.Helper()
		since := func(string) ([]string, error) { return []string{deleted}, nil }
		held := landing.StillHolds(t.Context(), root, map[string]plan.TestResult{key: {Commit: "before"}}, dataAt(""), since, nil, nil)("models", "./internal/seq2seq", key)
		return held.Holds
	}
	if current("fixtures/needle_upstream_calls.json") {
		t.Error("seq2seq's pass, its fixture deleted since while its test names it, is current; want it run again")
	}
	if !current("fixtures/unnamed.json") {
		t.Error("seq2seq's pass, a file no package names deleted since, is not current; want it left current")
	}
}

// Measurements sharing a package are owed independently. An unrelated
// edit costs no run, a changed reference owes one and shared weights owe both.
func TestSlowSuiteLoadAndMeasurementSelection(t *testing.T) {
	t.Parallel()
	root, _ := fixtureRepository(t)
	trunk := testcheck.Must(processlock.TrunkOf(t.Context(), t.TempDir()))(t)
	testcheck.WriteTextFile(t, root, "go.mod", "module overgo\n\ngo 1.26\n")
	const pkg = "./measure"
	testcheck.WriteTextFile(t, root, "measure/golden_test.go", "//go:build modeltest\n\npackage measure\nimport \"testing\"\n"+
		"func TestClip(t *testing.T) { draw() }\nfunc TestFrame(t *testing.T) { draw() }\n")
	source := func(value string) {
		testcheck.WriteTextFile(t, root, "measure/model.go", "package measure\nfunc draw() {}\nfunc other() int { return "+value+" }\n")
	}
	source("1")
	base := commitFixture(t, root, "two measurements of one model")
	data := t.TempDir()
	write := func(name, value string) string {
		testcheck.WriteTextFile(t, data, name, value)
		return filepath.Join(data, name)
	}
	weights := write("weights", "original")
	results := map[string]plan.TestResult{}
	reaches := map[string]plan.ExecutedReach{}
	for _, test := range []string{"TestClip", "TestFrame"} {
		key, ref := testKey(pkg, test), write(test, "golden")
		results[key] = plan.TestResult{Commit: base, Lane: "models", Reads: map[string]string{
			weights: plan.DataReadDigest(weights), ref: plan.DataReadDigest(ref),
		}}
		reaches[key] = plan.ExecutedReach{Commit: base, Machine: plan.MachineIdentity(), Functions: []string{"measure/model.go draw"}}
	}
	testcheck.NoError(t, plan.RecordTestReaches(trunk, reaches))
	lane := landing.CycleLane{Name: "models", Tags: "modeltest", Command: []string{"test"}, Packages: []string{pkg}}
	check := func(want ...string) {
		t.Helper()
		standing := testcheck.Must(landing.StandingResults(t.Context(), root, trunk, results))(t)
		steps, left, failed := testSteps(root, lane, func(pkg, test string) landing.Standing {
			return standing(lane.Name, pkg, testKey(pkg, test))
		})
		var got []string
		for _, step := range steps {
			got = append(got, step.test)
			path, _ := strings.CutPrefix(step.due, "data changed, ")
			if held, read := results[testKey(pkg, step.test)].Reads[path]; !read || held == plan.DataReadDigest(path) {
				t.Errorf("%s was due to %q, want a changed input it read", step.test, step.due)
			}
		}
		if !slices.Equal(got, want) || left[0] != len(results)-len(want) || len(failed) != 0 {
			t.Fatalf("due %v left %v failures %v, want only %v due", got, left, failed, want)
		}
	}
	source("2")
	commitFixture(t, root, "unrelated function")
	check()
	write("TestFrame", "changed")
	check("TestFrame")
	write("weights", "new weights")
	check("TestClip", "TestFrame")
}
